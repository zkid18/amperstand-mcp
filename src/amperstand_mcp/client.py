"""Async client for the Amperstand vault HTTP API.

Every failure surfaces as `VaultError` with a message written for the model:
what went wrong and what to try next. Messages never include the API key.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import quote

import httpx

DEFAULT_TIMEOUT_S = 30.0
# Reranked hybrid search runs a cross-encoder or an LLM over the candidates;
# on a small CPU-only host that takes tens of seconds.
RERANK_TIMEOUT_S = 120.0

# The most results a vault server without search options gives for one request.
LEGACY_LIMIT = 100

SearchMode = Literal["hybrid", "keyword", "semantic"]
ListOrder = Literal["captured", "updated"]

_SEMANTIC_UNAVAILABLE = {
    "embedding_provider_unavailable",
    "vector_index_unavailable",
    "feature_requires_openai_key",
}
_RERANK_UNAVAILABLE = {"rerank_unavailable", "rerank_provider_unavailable"}


class VaultError(Exception):
    """A vault request failed. The message is safe to show to the model."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Filters:
    """Which documents to consider. Days are YYYY-MM-DD, both ends included."""

    since: str | None = None
    until: str | None = None
    author: str | None = None
    type: str | None = None

    def given(self) -> dict[str, str]:
        return {k: v for k, v in vars(self).items() if v}


@dataclass(frozen=True)
class VaultConfig:
    base_url: str
    api_key: str
    # Where people open the vault in a browser, when that differs from base_url
    # (the remote server talks to the vault over loopback).
    public_url: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> VaultConfig:
        missing = [k for k in ("AMPERSTAND_URL", "AMPERSTAND_API_KEY") if not env.get(k, "").strip()]
        if missing:
            raise VaultError(
                f"{' and '.join(missing)} not set. Set AMPERSTAND_URL to the vault server "
                "(e.g. https://vault.example.com) and AMPERSTAND_API_KEY to its API key."
            )
        return cls(base_url=env["AMPERSTAND_URL"].strip().rstrip("/"), api_key=env["AMPERSTAND_API_KEY"].strip())


class VaultClient:
    def __init__(self, config: VaultConfig, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.config = config
        self._transport = transport
        # Whether the server takes the search options (filters, group_by, offset), as its
        # last answer showed. None until one comes. A server without them ignores them.
        self._has_options: bool | None = None

    def doc_url(self, doc_id: str) -> str:
        """Link to the doc in the server's web UI."""
        return f"{self.config.public_url or self.config.base_url}/ui/#/doc/{doc_id}"

    async def search(
        self,
        query: str,
        *,
        mode: SearchMode,
        limit: int,
        rerank: bool,
        filters: Filters = Filters(),
        offset: int = 0,
        one_per_doc: bool = False,
        prefer_recent: bool = False,
    ) -> dict[str, Any]:
        options: dict[str, Any] = dict(filters.given())
        if offset:
            options["offset"] = offset
        if one_per_doc:
            options["group_by"] = "doc"
        if prefer_recent:
            options["prefer_recent"] = True

        async def ask(n: int) -> dict[str, Any]:
            body = {"q": query, "limit": n, **options}
            if mode == "hybrid":
                timeout = RERANK_TIMEOUT_S if rerank else DEFAULT_TIMEOUT_S
                return await self._request(
                    "POST", "/vault/search/hybrid", timeout=timeout,
                    json={**body, "rerank": rerank, "allow_bm25_fallback": True},
                )
            if mode == "semantic":
                return await self._request("POST", "/vault/search/semantic", json=body)
            return await self._keyword_search(body)

        return await self._page(ask, options, limit=limit, offset=offset, by_doc=one_per_doc, slow=rerank)

    async def _keyword_search(self, body: dict[str, Any]) -> dict[str, Any]:
        """Servers from before `keyword` mode have `fts`, where punctuation can be
        a syntax error, and `substring`, which takes every word as it is."""
        for mode, unusable in (("keyword", 422), ("fts", 400)):
            try:
                return await self._request("POST", "/vault/search", json={**body, "mode": mode})
            except VaultError as exc:
                if exc.status != unusable:
                    raise
        return await self._request("POST", "/vault/search", json={**body, "mode": "substring"})

    async def get_doc(self, doc_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/vault/{_path_id(doc_id)}")

    async def related(self, doc_id: str, *, limit: int) -> dict[str, Any]:
        async def ask(n: int) -> dict[str, Any]:
            params = {"limit": n, "group_by": "doc"}
            return await self._request("GET", f"/vault/{_path_id(doc_id)}/related", params=params)

        return await self._page(ask, {"group_by": "doc"}, limit=limit, offset=0, by_doc=True, slow=False)

    async def _page(
        self,
        ask: Callable[[int], Awaitable[dict[str, Any]]],
        options: dict[str, Any],
        *,
        limit: int,
        offset: int,
        by_doc: bool,
        slow: bool,
    ) -> dict[str, Any]:
        """One page of results. `ask(n)` requests n of them.

        A server without search options ignores group_by and offset and answers with
        sections from the top. From one, ask for LEGACY_LIMIT sections and cut the page
        here, saying so when it comes out short. A slow (reranked) search isn't asked
        twice: its first answer is used, and later searches ask for the most at once.
        """
        cut_here = by_doc or offset > 0
        asked = LEGACY_LIMIT if cut_here and self._has_options is False else limit
        data = await ask(asked)
        self._has_options = "applied" in data
        if self._has_options:
            hits = data.get("results") or []
            if len(hits) > limit:  # asked for LEGACY_LIMIT before learning the server has options
                data = {**data, "results": hits[:limit], "has_more": True}
            return _settle(data, options)
        if not cut_here:
            return _settle(data, options)
        if asked < LEGACY_LIMIT and not slow and not _enough(data, asked, offset + limit, by_doc):
            asked = LEGACY_LIMIT
            data = await ask(asked)
        sections = data.get("results") or []
        hits = _group(sections) if by_doc else sections
        page = hits[offset : offset + limit]
        out = {**data, "results": page, "has_more": len(hits) > offset + limit}
        # Short because of the grouping or paging, not for want of matches. Such a server
        # may also cap its answer below what was asked for, so that can't tell.
        if len(page) < limit and len(sections) >= limit:
            missing = " or ".join(what for what, on in (("group by document", by_doc), ("page", offset > 0)) if on)
            out["note"] = (
                f"{len(page)} of the {limit} results asked for. This vault server can't {missing}, "
                f"so these come from its best {len(sections)} sections; the operator can update "
                "amperstand-core for more."
            )
        return _settle(out, {k: v for k, v in options.items() if k not in ("group_by", "offset")})

    async def list_docs(
        self,
        *,
        limit: int,
        order: ListOrder,
        since: str | None,
        cursor: str | None,
        filters: Filters = Filters(),
    ) -> dict[str, Any]:
        """`since` is about the last change; the dates in `filters` are about the capture."""
        params: dict[str, Any] = {"limit": limit, "order": order}
        if since:
            params["since"] = since
        if cursor:
            params["cursor"] = cursor
        names = {"since": "captured_since", "until": "captured_until"}
        given = {names.get(k, k): v for k, v in filters.given().items()}
        data = await self._request("GET", "/vault", params=params | given)
        if given and not await self._lists_filter():
            data["not_applied"] = sorted(given)
        return data

    async def _lists_filter(self) -> bool:
        """Whether the server filters lists. A list answer doesn't say which filters it
        used, but list filters come with the search options and GET /vault/authors: this
        asks for one author when no answer has shown the options yet. A server without
        the route answers 404; any other answer means the route is there."""
        if self._has_options is not True:
            try:
                await self._request("GET", "/vault/authors", params={"limit": 1})
                self._has_options = True
            except VaultError as exc:
                if exc.status is None:
                    raise
                self._has_options = exc.status != 404
        return self._has_options

    async def authors(self, *, limit: int, filters: Filters) -> dict[str, Any]:
        return await self._newer("/vault/authors", "a list of authors", {"limit": limit, **filters.given()})

    async def sync_status(self) -> dict[str, Any]:
        return await self._newer("/sync/status", "the state of its sources", {})

    async def _newer(self, path: str, what: str, params: dict[str, Any]) -> dict[str, Any]:
        """A route that older servers don't have."""
        try:
            return await self._request("GET", path, params=params)
        except VaultError as exc:
            if exc.status != 404:
                raise
            raise VaultError(
                f"This vault server is too old to give {what}. The operator needs to update amperstand-core.",
                status=404,
            ) from exc

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.config.api_key}", "Accept": "application/json"}
        try:
            async with httpx.AsyncClient(
                base_url=self.config.base_url, headers=headers, timeout=timeout, transport=self._transport
            ) as http:
                resp = await http.request(method, path, json=json, params=params)
        except httpx.TimeoutException as exc:
            hint = " Reranked searches are the slowest; retry with rerank=false." if timeout > DEFAULT_TIMEOUT_S else ""
            raise VaultError(f"The vault did not answer within {timeout:.0f} s.{hint}") from exc
        except httpx.HTTPError as exc:
            raise VaultError(
                f"Cannot reach the vault at {self.config.base_url} ({type(exc).__name__}). "
                "Check AMPERSTAND_URL and that the server is running."
            ) from exc
        if resp.status_code >= 400:
            raise VaultError(_describe_error(resp, path), status=resp.status_code)
        try:
            return resp.json()
        except ValueError as exc:
            raise VaultError(f"The vault returned a non-JSON response for {path}.") from exc


def _settle(data: dict[str, Any], wanted: Iterable[str]) -> dict[str, Any]:
    """Name the options the server didn't use in `not_applied`. A server with search
    options lists the ones it used in `applied`; one without them ignores them all."""
    missing = set(wanted) - (data.get("applied") or {}).keys()
    return {**data, "not_applied": sorted(missing)} if missing else data


def _group(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each doc's best section, in order, with how many of its sections matched."""
    first: dict[str, dict[str, Any]] = {}
    for hit in sections:
        seen = first.setdefault(hit["doc_id"], {**hit, "matches": 0})
        seen["matches"] += 1
    return list(first.values())


def _enough(data: dict[str, Any], asked: int, needed: int, by_doc: bool) -> bool:
    """Whether an answer of a server without search options can fill the page: it
    has enough results, or fewer than asked for, so nothing more to get."""
    sections = data.get("results") or []
    if len(sections) < asked:
        return True
    return len(_group(sections) if by_doc else sections) >= needed


def _path_id(doc_id: str) -> str:
    return quote(doc_id.strip(), safe="")


def _error_parts(resp: httpx.Response) -> tuple[str | None, str]:
    """Return (error code, human detail) from a vault error body."""
    try:
        body = resp.json()
    except ValueError:
        return None, resp.text[:200]
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, dict):
        return detail.get("error"), str(detail.get("detail") or "")
    if isinstance(detail, list):  # request validation errors
        msgs = [
            f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}" for e in detail if isinstance(e, dict)
        ]
        return None, "; ".join(msgs)
    return None, str(detail or "")


def _describe_error(resp: httpx.Response, path: str) -> str:
    status = resp.status_code
    code, detail = _error_parts(resp)
    if status in (401, 403):
        return f"The vault rejected the API key (HTTP {status}). Check that AMPERSTAND_API_KEY matches the server's key."
    if status == 404:
        return f"Not found: {path}. Doc ids come from amperstand_search or amperstand_list_recent results."
    if status == 422:
        return f"The vault rejected the request: {detail or 'invalid parameters'}."
    if status == 503 and code == "vec_index_model_mismatch":
        return (
            "Semantic search is unavailable: the server's vector index was built with a different embedding "
            "model (vec_index_model_mismatch). The server operator needs to run `amperstand-admin vec-rebuild "
            "--force`. Retry with mode='keyword' meanwhile."
        )
    if status == 503 and code in _SEMANTIC_UNAVAILABLE:
        return f"Semantic search is unavailable on this server ({code}). Retry with mode='keyword'."
    if status == 503 and code in _RERANK_UNAVAILABLE:
        return f"Reranking is unavailable on this server ({code}). Retry with rerank=false."
    suffix = f" ({code})" if code else ""
    return f"The vault returned HTTP {status}{suffix}: {detail or resp.reason_phrase}."
