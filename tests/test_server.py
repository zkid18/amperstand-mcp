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
    assert set(tools) == {
        "amperstand_search", "amperstand_get_doc", "amperstand_related_docs", "amperstand_list_recent",
        "amperstand_list_authors", "amperstand_sync_status",
    }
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
    assert fake.last_body == {
        "q": "hardware iteration", "limit": 10, "group_by": "doc", "rerank": False, "allow_bm25_fallback": True,
    }
    out = text(result)
    assert not result.is_error
    assert DOC_ID in out and f"{BASE}/ui/#/doc/{DOC_ID}" in out
    assert "Hardware iteration is slow because" in out  # whitespace collapsed
    assert "embeddings: onnx/granite" in out


@pytest.mark.anyio
async def test_keyword_mode_never_reranks():
    client, fake = make({("POST", "/vault/search"): httpx.Response(200, json={"results": []})})
    async with client:
        result = await client.call_tool("amperstand_search", {"query": "exact phrase", "mode": "keyword", "rerank": True})
    assert fake.last_body == {"q": "exact phrase", "limit": 10, "group_by": "doc", "mode": "keyword"}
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
    assert "1. **Doc**" in out and "****" not in out
    assert "Section: Takeaways" in out
    assert "-0.03" not in out


def test_config_requires_url_and_key():
    with pytest.raises(VaultError, match="AMPERSTAND_URL and AMPERSTAND_API_KEY"):
        VaultConfig.from_env({})
    cfg = VaultConfig.from_env({"AMPERSTAND_URL": " http://vault.test/ ", "AMPERSTAND_API_KEY": "k"})
    assert cfg.base_url == "http://vault.test"


NEW_HIT = {**HIT, "title": "Why hardware is hard", "author": "Ann Lee", "type": "newsletter",
           "captured_at": "2026-11-12T08:41:09Z", "matches": 3}


@pytest.mark.anyio
async def test_filters_reach_the_vault_and_hits_say_who_and_when():
    applied = {"since": "2026-11-01", "author": "ann", "type": "newsletter", "group_by": "doc", "offset": 10}
    answer = {"results": [NEW_HIT], "applied": applied, "has_more": True}
    client, fake = make({("POST", "/vault/search/hybrid"): httpx.Response(200, json=answer)})
    async with client:
        out = text(await client.call_tool("amperstand_search", {
            "query": "x", "since": "2026-11-01", "author": "ann", "type": "newsletter", "offset": 10}))
    assert {k: fake.last_body[k] for k in applied} == applied
    assert "until" not in fake.last_body and "prefer_recent" not in fake.last_body
    assert "11. **Why hardware is hard**" in out
    assert "Ann Lee · 2026-11-12 · newsletter · 3 matching sections" in out
    assert "Section: Iteration speed" in out
    assert "offset=11" in out and "ignored" not in out


@pytest.mark.anyio
async def test_an_old_server_that_ignores_filters_is_pointed_out():
    other = {**HIT, "section_title": "Second section"}
    client, _ = make({("POST", "/vault/search/hybrid"): httpx.Response(200, json={"results": [HIT, other]})})
    async with client:
        args = {"query": "x", "since": "2026-11-01", "author": "ann"}
        out = text(await client.call_tool("amperstand_search", args))
        empty = text(await client.call_tool("amperstand_search", {**args, "response_format": "json"}))
        plain_call = text(await client.call_tool("amperstand_search", {"query": "x"}))
    assert "**This vault server ignored author, since.** The results are not filtered by them" in out
    assert json.loads(empty)["not_applied"] == ["author", "since"]
    assert "ignored" not in plain_call
    assert plain_call.count(DOC_ID + "`") == 1 and "2 matching sections" in plain_call  # grouped here instead


@pytest.mark.anyio
@pytest.mark.parametrize("query, expected", [("x", ["keyword", "fts"]), ("Ann's", ["keyword", "fts", "substring"])])
async def test_keyword_mode_falls_back_on_an_old_server(query: str, expected: list[str]):
    modes = []

    def vault(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        modes.append(body["mode"])
        status = {"keyword": 422, "fts": 400 if "'" in body["q"] else 200}.get(body["mode"], 200)
        return httpx.Response(status, json={"detail": "syntax error", "results": [HIT]})

    c = VaultClient(VaultConfig(BASE, API_KEY), transport=httpx.MockTransport(vault))
    async with Client(build_server(c)) as client:
        result = await client.call_tool("amperstand_search", {"query": query, "mode": "keyword"})
    assert modes == expected and not result.is_error


LISTED = {k: v for k, v in DOC.items() if k != "body"}


@pytest.mark.anyio
async def test_list_recent_trusts_a_server_with_filters():
    # The author comes from the body's front matter, so the listed metadata doesn't show it.
    authors = {"items": [{"author": "Ann Lee", "docs": 1, "last_captured": None}]}
    client, fake = make({("GET", "/vault"): httpx.Response(200, json={"items": [LISTED]}),
                         ("GET", "/vault/authors"): httpx.Response(200, json=authors)})
    async with client:
        first = text(await client.call_tool("amperstand_list_recent", {"captured_since": "2026-11-01", "author": "ann"}))
        again = text(await client.call_tool("amperstand_list_recent", {"type": "newsletter"}))
    assert dict(fake.requests[0].url.params) == {
        "limit": "20", "order": "captured", "captured_since": "2026-11-01", "author": "ann"}
    assert "ignored" not in first and "ignored" not in again
    assert [r.url.path for r in fake.requests] == ["/vault", "/vault/authors", "/vault"]  # asked once


@pytest.mark.anyio
async def test_list_recent_flags_filters_an_old_server_ignored():
    client, _ = make({("GET", "/vault"): httpx.Response(200, json={"items": [LISTED]})})
    async with client:
        by_author = text(await client.call_tool("amperstand_list_recent", {"author": "ann"}))
        by_date = json.loads(text(await client.call_tool(
            "amperstand_list_recent", {"captured_since": "2026-11-01", "response_format": "json"})))
        unfiltered = text(await client.call_tool("amperstand_list_recent", {}))
    assert "**This vault server ignored author.** The results are not filtered by them" in by_author
    assert by_date["not_applied"] == ["captured_since"]
    assert "ignored" not in unfiltered


@pytest.mark.anyio
async def test_a_search_answer_tells_whether_lists_are_filtered():
    answer = {"results": [HIT], "applied": {"group_by": "doc", "offset": 0, "prefer_recent": False}}
    client, fake = make({("GET", "/vault"): httpx.Response(200, json={"items": [LISTED]}),
                         ("POST", "/vault/search/hybrid"): httpx.Response(200, json=answer)})
    async with client:
        await client.call_tool("amperstand_search", {"query": "x"})
        out = text(await client.call_tool("amperstand_list_recent", {"author": "ann"}))
    assert "ignored" not in out and "/vault/authors" not in [r.url.path for r in fake.requests]


def sections(docs: int, per_doc: int = 4) -> list[dict]:
    """What a server without search options answers: sections, best first, a doc's together."""
    return [{**HIT, "doc_id": f"D{d:02}", "section_title": f"s{i}"} for d in range(docs) for i in range(per_doc)]


def old_server(pool: list[dict], limits: list[int], *, then_new_after: int | None = None, cap: int = 100):
    """A vault that ignores group_by and offset and answers at most `cap` results;
    records the limit of each request."""

    def vault(request: httpx.Request) -> httpx.Response:
        limit = json.loads(request.content)["limit"] if request.content else int(request.url.params["limit"])
        limits.append(limit)
        limit = min(limit, cap)
        if then_new_after is not None and len(limits) > then_new_after:
            docs = [{**h, "matches": 4} for h in pool[::4]]
            return httpx.Response(200, json={"results": docs[:limit], "applied": {"group_by": "doc"}, "has_more": False})
        return httpx.Response(200, json={"results": pool[:limit]})

    return Client(build_server(VaultClient(VaultConfig(BASE, API_KEY), transport=httpx.MockTransport(vault))))


@pytest.mark.anyio
async def test_an_old_server_is_asked_for_enough_sections_to_fill_the_page():
    limits: list[int] = []
    async with old_server(sections(25), limits) as client:
        first = json.loads(text(await client.call_tool("amperstand_search", {"query": "x", "response_format": "json"})))
        page3 = text(await client.call_tool("amperstand_search", {"query": "x", "offset": 20}))
        related = json.loads(text(await client.call_tool(
            "amperstand_related_docs", {"doc_id": DOC_ID, "limit": 5, "response_format": "json"})))
    assert limits == [10, 100, 100, 100]  # after the first answer, the most is asked for at once
    assert first["count"] == 10 and first["has_more"] is True and first["note"] is None
    assert [h["doc_id"] for h in first["results"]] == [f"D{d:02}" for d in range(10)]
    assert first["results"][0]["matches"] == 4
    assert "21. **" in page3 and "25. **" in page3 and "26. **" not in page3
    assert "5 of the 10 results asked for. This vault server can't group by document or page" in page3
    assert related["count"] == 5 and related["note"] is None


@pytest.mark.anyio
async def test_an_old_server_is_not_asked_twice_for_a_reranked_search():
    limits: list[int] = []
    async with old_server(sections(25), limits) as client:
        out = text(await client.call_tool("amperstand_search", {"query": "x", "rerank": True}))
    assert limits == [10]
    assert "3 of the 10 results asked for. This vault server can't group by document, so" in out
    assert "best 10 sections" in out


@pytest.mark.anyio
async def test_a_short_page_from_an_old_server_with_little_to_give_has_no_note():
    limits: list[int] = []
    async with old_server(sections(2), limits) as client:  # 8 sections in all
        out = text(await client.call_tool("amperstand_search", {"query": "x"}))
    assert limits == [10] and "2 results" in out and "asked for" not in out


@pytest.mark.anyio
async def test_an_old_server_that_caps_its_answer_still_gets_the_note():
    limits: list[int] = []
    async with old_server(sections(25), limits, cap=60) as client:  # 15 docs in its 60 sections
        out = json.loads(text(await client.call_tool(
            "amperstand_search", {"query": "x", "offset": 10, "response_format": "json"})))
    assert limits == [10, 100]
    assert out["count"] == 5 and out["has_more"] is False
    assert out["note"].startswith("5 of the 10 results asked for") and "best 60 sections" in out["note"]


@pytest.mark.anyio
async def test_a_server_updated_meanwhile_gets_its_page_cut_to_the_limit():
    limits: list[int] = []
    async with old_server(sections(25), limits, then_new_after=2) as client:
        await client.call_tool("amperstand_search", {"query": "x"})  # old: asks 10, then 100
        out = json.loads(text(await client.call_tool("amperstand_search", {"query": "x", "response_format": "json"})))
    assert limits == [10, 100, 100]
    assert out["count"] == 10 and out["has_more"] is True and out["not_applied"] == [] and out["note"] is None


@pytest.mark.anyio
async def test_get_doc_names_the_author_and_can_leave_out_links():
    body = "![logo](https://i/x.png)\n\n[![pic](https://i/y.png)](https://t/1)\n\nRead [this](https://t/very-long) now\u200b."
    doc = {**DOC, "body": body, "extra": {"author": "Ann Lee"}}
    client, _ = make({("GET", f"/vault/{DOC_ID}"): httpx.Response(200, json=doc)})
    async with client:
        full = text(await client.call_tool("amperstand_get_doc", {"doc_id": DOC_ID}))
        short = text(await client.call_tool("amperstand_get_doc", {"doc_id": DOC_ID, "plain_text": True}))
    assert "- author: Ann Lee" in full and "https://t/very-long" in full
    assert "Read this now." in short and "https://t" not in short and "https://i" not in short


@pytest.mark.anyio
async def test_authors_and_sync_status():
    sync = {
        "mailboxes": [
            {"account": "main", "state": "failing", "last_message_at": "2026-11-12T08:41:09Z", "last_error": "bad login", "gave_up": 2},
            {"account": "work", "state": "ok", "last_message_at": "2026-11-12T08:41:09Z", "last_saved_at": None},
        ],
        "feeds": [{"url": "https://blog.test/feed", "last_status": "failed", "last_error": "HTTP 404"}],
        "types": [{"type": None, "docs": 3, "last_captured": "2026-11-01T00:00:00Z"}],
    }
    authors = {"items": [{"author": "Ann Lee", "docs": 4, "last_captured": "2026-11-12T08:41:09Z"}]}
    client, fake = make({("GET", "/sync/status"): httpx.Response(200, json=sync),
                         ("GET", "/vault/authors"): httpx.Response(200, json=authors)})
    async with client:
        status = text(await client.call_tool("amperstand_sync_status", {}))
        who = text(await client.call_tool("amperstand_list_authors", {"type": "newsletter"}))
    assert "main: **failing**" in status and "Error: bad login. 2 could not be saved" in status
    assert "work: ok" in status and "**failed**" in status and "(no type): 2026-11-01" in status
    assert "**Ann Lee**: 4, newest 2026-11-12" in who
    assert dict(fake.requests[-1].url.params) == {"limit": "100", "type": "newsletter"}


@pytest.mark.anyio
@pytest.mark.parametrize("tool", ["amperstand_sync_status", "amperstand_list_authors"])
async def test_tools_an_old_server_cannot_answer_say_so(tool: str):
    client, _ = make({})
    async with client:
        result = await client.call_tool(tool, {})
    assert result.is_error and "too old" in text(result)


@pytest.mark.anyio
async def test_a_stopped_mailbox_shows_why():
    sync = {"mailboxes": [{"account": "yahoo", "mailbox": "Newsletters", "state": "stopped",
                           "last_check_at": "2026-06-24T10:00:00Z", "last_error": "LOGIN failed",
                           "last_error_at": "2026-06-24T10:00:00Z", "to_retry": 3}],
            "feeds": [], "types": []}
    client, _ = make({("GET", "/sync/status"): httpx.Response(200, json=sync)})
    async with client:
        out = text(await client.call_tool("amperstand_sync_status", {}))
    assert "- yahoo (Newsletters): **stopped**, last check 2026-06-24 10:00" in out
    assert "Error at 2026-06-24 10:00: LOGIN failed. 3 waiting to be saved again" in out


@pytest.mark.anyio
async def test_an_ignored_ordering_option_is_not_called_a_filter():
    client, _ = make({("POST", "/vault/search/hybrid"): httpx.Response(200, json={"results": [HIT]})})
    async with client:
        out = text(await client.call_tool("amperstand_search", {"query": "x", "prefer_recent": True}))
    assert "**This vault server ignored prefer_recent.** The operator can update amperstand-core" in out
    assert "not filtered" not in out
