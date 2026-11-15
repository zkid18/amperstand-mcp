"""End-to-end tests: a real MCP client talks to the server in-process; the vault is a mock transport."""

from __future__ import annotations

import json

import httpx
import pytest
from mcp import Client

from amperstand_mcp.client import VaultClient, VaultConfig, VaultError
from amperstand_mcp.format import clean
from amperstand_mcp.server import build_server

API_KEY = "test-key-do-not-leak"
BASE = "http://vault.test"
DOC_ID = "01KR547PA7YJMQCJT1TDJKCCMD"

HIT = {
    "doc_id": DOC_ID,
    "section_title": "Why hardware is hard",
    "section_path": ["Why hardware is hard", "Iteration speed"],
    "snippet": "Hardware iteration is   slow\nbecause",
    "score": 0.0321,
}
DOC = {
    "id": DOC_ID,
    "path": "docs/2026/11/x.md",
    "title": "Why hardware development is hard",
    "source": "https://danluu.com/why-hardware-development-is-hard/",
    "type": "article",
    "content_type": "article",
    "captured": "2026-11-12T08:41:09Z",
    "updated": "2026-11-12T08:41:09Z",
    "captured_at": "2026-11-12T08:41:09Z",
    "updated_at": "2026-11-12T08:41:09Z",
    "tags": ["hardware"],
    "extra": {},
    "content_hash": "abc",
    "body_hash": "def",
    "body": "x" * 2500,
}


class FakeVault:
    """Records requests and answers with canned responses keyed by (method, path)."""

    def __init__(self, routes: dict[tuple[str, str], httpx.Response]):
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.routes.get((request.method, request.url.path), httpx.Response(404, json={"detail": "Not Found"}))

    @property
    def last_body(self) -> dict:
        return json.loads(self.requests[-1].content)


def make(routes: dict) -> tuple[Client, FakeVault]:
    fake = FakeVault(routes)
    vault = VaultClient(VaultConfig(BASE, API_KEY), transport=httpx.MockTransport(fake))
    return Client(build_server(vault)), fake


def text(result) -> str:
    return "\n".join(c.text for c in result.content)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_lists_read_only_tools_and_prompt():
    client, _ = make({})
    async with client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        prompts = [p.name for p in (await client.list_prompts()).prompts]
    assert set(tools) == {"amperstand_search", "amperstand_get_doc", "amperstand_related_docs", "amperstand_list_recent"}
    for tool in tools.values():
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
    assert prompts == ["amperstand_research"]


@pytest.mark.anyio
async def test_hybrid_search_sends_auth_and_fallback_and_formats_hits():
    meta = {"mode": "hybrid", "embed_provider": "onnx", "embed_model": "granite", "rerank_requested": False}
    client, fake = make({("POST", "/vault/search/hybrid"): httpx.Response(200, json={"results": [HIT], "meta": meta})})
    async with client:
        result = await client.call_tool("amperstand_search", {"query": "hardware iteration"})
    req = fake.requests[-1]
    assert req.headers["Authorization"] == f"Bearer {API_KEY}"
    assert fake.last_body == {"q": "hardware iteration", "limit": 10, "rerank": False, "allow_bm25_fallback": True}
    out = text(result)
    assert not result.is_error
    assert DOC_ID in out and f"{BASE}/ui/#/doc/{DOC_ID}" in out
    assert "Hardware iteration is slow because" in out  # whitespace collapsed
    assert "embeddings: onnx/granite" in out


@pytest.mark.anyio
async def test_keyword_mode_uses_fts_and_never_reranks():
    client, fake = make({("POST", "/vault/search"): httpx.Response(200, json={"results": []})})
    async with client:
        result = await client.call_tool("amperstand_search", {"query": "exact phrase", "mode": "keyword", "rerank": True})
    assert fake.last_body == {"q": "exact phrase", "limit": 10, "mode": "fts"}
    assert "No results" in text(result)


@pytest.mark.anyio
async def test_index_mismatch_is_an_actionable_tool_error_without_the_key():
    body = {"detail": {"error": "vec_index_model_mismatch", "detail": "index onnx/a@384 != openai/b@512"}}
    client, _ = make({("POST", "/vault/search/hybrid"): httpx.Response(503, json=body)})
    async with client:
        result = await client.call_tool("amperstand_search", {"query": "anything"})
    out = text(result)
    assert result.is_error
    assert "vec-rebuild --force" in out and "mode='keyword'" in out
    assert API_KEY not in out


@pytest.mark.anyio
async def test_bad_key_message():
    body = {"detail": {"error": "invalid_api_key", "detail": "bad"}}
    client, _ = make({("GET", "/vault"): httpx.Response(401, json=body)})
    async with client:
        result = await client.call_tool("amperstand_list_recent", {})
    assert result.is_error and "AMPERSTAND_API_KEY" in text(result)


@pytest.mark.anyio
async def test_get_doc_pages_long_bodies():
    client, _ = make({("GET", f"/vault/{DOC_ID}"): httpx.Response(200, json=DOC)})
    async with client:
        first = await client.call_tool("amperstand_get_doc", {"doc_id": DOC_ID, "max_chars": 1000})
        last = await client.call_tool(
            "amperstand_get_doc", {"doc_id": DOC_ID, "offset": 2000, "max_chars": 1000, "response_format": "json"}
        )
    assert "offset=1000" in text(first) and "Why hardware development is hard" in text(first)
    data = json.loads(text(last))
    assert data["body"] == "x" * 500 and data["truncated"] is False and data["next_offset"] is None
    assert "content_hash" not in data and data["url"].endswith(DOC_ID)


@pytest.mark.anyio
async def test_get_doc_rejects_path_like_ids_before_any_request():
    client, fake = make({})
    async with client:
        result = await client.call_tool("amperstand_get_doc", {"doc_id": "../../health"})
    assert result.is_error and fake.requests == []


@pytest.mark.anyio
async def test_unknown_doc_points_to_search():
    client, _ = make({})
    async with client:
        result = await client.call_tool("amperstand_related_docs", {"doc_id": DOC_ID})
    assert result.is_error and "amperstand_search" in text(result)


@pytest.mark.anyio
async def test_list_recent_passes_paging_and_reports_cursor():
    meta_only = {k: v for k, v in DOC.items() if k != "body"}
    page = {"items": [meta_only], "next_cursor": "c2"}
    client, fake = make({("GET", "/vault"): httpx.Response(200, json=page)})
    async with client:
        result = await client.call_tool("amperstand_list_recent", {"limit": 5, "since": "2026-11-01", "cursor": "c1"})
    params = dict(fake.requests[-1].url.params)
    assert params == {"limit": "5", "order": "captured", "since": "2026-11-01", "cursor": "c1"}
    assert 'cursor="c2"' in text(result)


@pytest.mark.anyio
async def test_unreachable_vault():
    def boom(request):
        raise httpx.ConnectError("refused")

    vault = VaultClient(VaultConfig(BASE, API_KEY), transport=httpx.MockTransport(boom))
    async with Client(build_server(vault)) as client:
        result = await client.call_tool("amperstand_list_recent", {})
    assert result.is_error and "Cannot reach the vault" in text(result)


@pytest.mark.anyio
async def test_research_prompt_includes_question():
    client, _ = make({})
    async with client:
        result = await client.get_prompt("amperstand_research", {"question": "What did Dan Luu say about hardware?"})
    body = result.messages[0].content.text
    assert "What did Dan Luu say about hardware?" in body and "amperstand_search" in body


def test_clean_strips_markup_and_tracking_urls():
    raw = (
        "…4272-bf37-57ffd219f4c6?j=eyJ1IjoiNndtMGMifQ.FKZnV4yDO9r1W3mXiFPvoTkXx7p4iMXPKOi9UqQpNhQ), including "
        "[Holistic <mark>Hardware</mark> Process](https://substack.com/redirect/167bc614?j=x) "
        "![logo](https://img/x.png) **bold**"
    )
    assert clean(raw) == "… including Holistic Hardware Process bold"
    assert clean("see [Hardware 101](https://substack.com…") == "see Hardware 101"
    assert clean("![only an image](https://img/x.png) …") == ""


@pytest.mark.anyio
async def test_markdown_hits_dedupe_section_path_and_hide_raw_scores():
    hit = {**HIT, "section_title": "**Takeaways**", "section_path": ["Doc", "Doc", "**Takeaways**"], "score": -0.03}
    client, _ = make({("POST", "/vault/search/hybrid"): httpx.Response(200, json={"results": [hit]})})
    async with client:
        out = text(await client.call_tool("amperstand_search", {"query": "x"}))
    assert "**Takeaways**" in out and "****" not in out
    assert "Section: Doc › Takeaways" in out
    assert "-0.03" not in out


def test_config_requires_url_and_key():
    with pytest.raises(VaultError, match="AMPERSTAND_URL and AMPERSTAND_API_KEY"):
        VaultConfig.from_env({})
    cfg = VaultConfig.from_env({"AMPERSTAND_URL": " http://vault.test/ ", "AMPERSTAND_API_KEY": "k"})
    assert cfg.base_url == "http://vault.test"
