"""MCP server exposing an Amperstand vault: search, read, related docs, recent captures."""

from __future__ import annotations

import logging
import os
import sys
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from . import __version__
from .client import Filters, ListOrder, SearchMode, VaultClient, VaultConfig, VaultError
from .format import ResponseFormat, format_authors, format_doc, format_hits, format_list, format_sync

INSTRUCTIONS = """\
Tools for the user's Amperstand vault: a private library of captured articles, video transcripts, \
newsletters, RSS items and notes. Search it, read documents in full, and find related ones. \
Cite documents by their doc_id. When the question names a period, a person or a kind of source, use \
since, until, author and type instead of putting them in the query: a year in the query also matches \
older texts that mention it. Hybrid search with rerank=true can take 30 seconds or more; \
leave it off unless precision matters more than speed."""

RESEARCH_PROMPT = """\
Answer the question below from my Amperstand vault. Use the amperstand_* tools; don't use web \
search unless I ask for it.

Question: {question}

How to search:
1. Run amperstand_search with the question, then with two or three rephrasings: synonyms, \
narrower terms, or another language if the vault may hold material in it. Limit by since, until, \
author or type when the question does.
2. Open the most promising hits with amperstand_get_doc before relying on them; snippets can \
mislead. Use amperstand_related_docs to widen from a strong hit.
3. For "what do the people I follow think", list them with amperstand_list_authors, then search \
again per author; one search shows only the closest few.
4. Use mode="keyword" for exact phrases, names and quoted strings. Set rerank=true only for a \
final precision pass.

How to answer:
- Cite every claim from the vault with its doc id in square brackets, e.g. [01KR547PA7YJMQCJT1TDJKCCMD]. \
Cite only ids the tools returned.
- Quote a sentence or two when a claim depends on exact wording.
- If three different searches find nothing relevant, say the vault has nothing on it. Label \
anything you add from outside the vault."""

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

DocId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=64,
        pattern=r"^[0-9A-Za-z_-]+$",
        description="Document id (a ULID such as 01KR547PA7YJMQCJT1TDJKCCMD) from a search or list result.",
    ),
]
Since = Annotated[
    str | None, Field(description="Only documents captured on or after this day, YYYY-MM-DD. A newsletter counts from the day it was sent.")
]
Until = Annotated[str | None, Field(description="Only documents captured up to this day, YYYY-MM-DD, that day included.")]
Author = Annotated[
    str | None, Field(max_length=200, description="Only this author: a name, part of one, or a sender's address. Case and accents don't matter.")
]
DocType = Annotated[
    str | None, Field(max_length=50, description="Only this type, e.g. newsletter, article, video, telegram.")
]
Fmt = Annotated[
    ResponseFormat,
    Field(description="'markdown' for reading (default) or 'json' for structured processing."),
]


def build_server(client: VaultClient, **server_options: Any) -> MCPServer:
    """Build the server. `server_options` go to MCPServer (the remote server passes its auth settings)."""
    mcp = MCPServer(
        "amperstand_mcp",
        title="Amperstand vault",
        instructions=INSTRUCTIONS,
        version=__version__,
        **server_options,
    )

    @mcp.tool(title="Search the vault", annotations=READ_ONLY)
    async def amperstand_search(
        query: Annotated[str, Field(min_length=1, max_length=500, description="What to look for, in natural language or exact words.")],
        mode: Annotated[
            SearchMode,
            Field(
                description=(
                    "'hybrid' (default): keyword + semantic, best for most questions. "
                    "'keyword': exact words, names and phrases. 'semantic': meaning only."
                )
            ),
        ] = "hybrid",
        limit: Annotated[int, Field(ge=1, le=50, description="Maximum results.")] = 10,
        rerank: Annotated[
            bool,
            Field(description="Hybrid only: re-score candidates for precision. Much slower (often 20-60 s)."),
        ] = False,
        since: Since = None,
        until: Until = None,
        author: Author = None,
        type: DocType = None,
        one_per_doc: Annotated[
            bool, Field(description="One result per document, its best section (default). false: every matching section.")
        ] = True,
        prefer_recent: Annotated[bool, Field(description="Let newer documents move up among the best matches.")] = False,
        offset: Annotated[int, Field(ge=0, le=500, description="Results to skip, for the next page.")] = 0,
        response_format: Fmt = "markdown",
    ) -> str:
        """Search the vault. Each result has the document's title, author, date, type, doc_id, best passage and a link.

        Read a hit in full with amperstand_get_doc before quoting it. If semantic search is unavailable on the server, hybrid
        mode answers with keyword-only results and says so.
        """
        try:
            data = await client.search(
                query,
                mode=mode,
                limit=limit,
                rerank=rerank and mode == "hybrid",
                filters=Filters(since=since, until=until, author=author, type=type),
                offset=offset,
                one_per_doc=one_per_doc,
                prefer_recent=prefer_recent,
            )
        except VaultError as exc:
            raise ToolError(str(exc)) from exc
        return format_hits(
            data,
            heading=f'## Vault search: "{query}" ({mode})',
            client=client,
            fmt=response_format,
            empty_hint="Try other wording, another language, wider dates, or mode='keyword' for exact phrases.",
            offset=offset,
        )

    @mcp.tool(title="Read a document", annotations=READ_ONLY)
    async def amperstand_get_doc(
        doc_id: DocId,
        offset: Annotated[int, Field(ge=0, description="Character offset into the body, for paging long documents.")] = 0,
        max_chars: Annotated[int, Field(ge=500, le=100_000, description="Maximum body characters to return.")] = 20_000,
        plain_text: Annotated[
            bool,
            Field(description="Leave out images and link addresses. Much shorter for newsletters. Offsets then count the shorter text."),
        ] = False,
        response_format: Fmt = "markdown",
    ) -> str:
        """Read one document: title, author, source URL, type, capture date, tags and the Markdown body.

        Long bodies are returned in pages of max_chars; the result says which offset to request next.
        """
        try:
            doc = await client.get_doc(doc_id)
        except VaultError as exc:
            raise ToolError(str(exc)) from exc
        return format_doc(doc, offset=offset, max_chars=max_chars, client=client, fmt=response_format, plain_text=plain_text)

    @mcp.tool(title="Find related documents", annotations=READ_ONLY)
    async def amperstand_related_docs(
        doc_id: DocId,
        limit: Annotated[int, Field(ge=1, le=50, description="Maximum results.")] = 10,
        response_format: Fmt = "markdown",
    ) -> str:
        """Find documents similar in meaning to the given one ("more like this").

        Needs semantic search on the server; the error says when it is unavailable.
        """
        try:
            data = await client.related(doc_id, limit=limit)
        except VaultError as exc:
            raise ToolError(str(exc)) from exc
        return format_hits(
            data,
            heading=f"## Related to `{doc_id}`",
            client=client,
            fmt=response_format,
            empty_hint="The document may not be embedded yet.",
        )

    @mcp.tool(title="List recent captures", annotations=READ_ONLY)
    async def amperstand_list_recent(
        limit: Annotated[int, Field(ge=1, le=100, description="Maximum documents per page.")] = 20,
        order: Annotated[
            ListOrder, Field(description="'captured' (newest captures first) or 'updated' (newest edits first).")
        ] = "captured",
        since: Annotated[
            str | None,
            Field(description="Only documents changed after this ISO 8601 date or time, e.g. 2026-11-01. For the capture date use captured_since."),
        ] = None,
        captured_since: Since = None,
        captured_until: Until = None,
        author: Author = None,
        type: DocType = None,
        cursor: Annotated[str | None, Field(description="next_cursor from a previous call, for the next page.")] = None,
        response_format: Fmt = "markdown",
    ) -> str:
        """List documents newest first, with id, title, type, capture date and source URL. Pages with cursor."""
        try:
            data = await client.list_docs(
                limit=limit,
                order=order,
                since=since,
                cursor=cursor,
                filters=Filters(since=captured_since, until=captured_until, author=author, type=type),
            )
        except VaultError as exc:
            raise ToolError(str(exc)) from exc
        return format_list(data, client=client, fmt=response_format)

    @mcp.tool(title="List authors", annotations=READ_ONLY)
    async def amperstand_list_authors(
        since: Since = None,
        until: Until = None,
        type: DocType = None,
        limit: Annotated[int, Field(ge=1, le=1000, description="Maximum authors.")] = 100,
        response_format: Fmt = "markdown",
    ) -> str:
        """Who the vault holds: every author with the number of documents and the newest date, most documents first.

        Use it to go person by person with the author filter of amperstand_search.
        """
        try:
            data = await client.authors(limit=limit, filters=Filters(since=since, until=until, type=type))
        except VaultError as exc:
            raise ToolError(str(exc)) from exc
        return format_authors(data, fmt=response_format)

    @mcp.tool(title="Check what feeds the vault", annotations=READ_ONLY)
    async def amperstand_sync_status(response_format: Fmt = "markdown") -> str:
        """Is every source still bringing things in? Each mailbox with its state, last check, newest mail and last
        error; each RSS feed with its last sync and error; and the newest document of each type. Use it when
        something expected is missing from the vault.
        """
        try:
            data = await client.sync_status()
        except VaultError as exc:
            raise ToolError(str(exc)) from exc
        return format_sync(data, fmt=response_format)

    @mcp.prompt(title="Research a question from the vault")
    def amperstand_research(question: str) -> str:
        """Answer a question from the vault with cited doc ids, searching several angles first."""
        return RESEARCH_PROMPT.format(question=question)

    return mcp


def main() -> None:
    # httpx logs every request at INFO; on stdio that lands in the client's server log.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        config = VaultConfig.from_env(os.environ)
    except VaultError as exc:
        print(f"amperstand-mcp: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    build_server(VaultClient(config)).run("stdio")


if __name__ == "__main__":
    main()
