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
from .client import ListOrder, SearchMode, VaultClient, VaultConfig, VaultError
from .format import ResponseFormat, format_doc, format_hits, format_list

INSTRUCTIONS = """\
Tools for the user's Amperstand vault: a private library of captured articles, video transcripts, \
newsletters, RSS items and notes. Search it, read documents in full, and find related ones. \
Cite documents by their doc_id. Hybrid search with rerank=true can take 30 seconds or more; \
leave it off unless precision matters more than speed."""

RESEARCH_PROMPT = """\
Answer the question below from my Amperstand vault. Use the amperstand_* tools; don't use web \
search unless I ask for it.

Question: {question}

How to search:
1. Run amperstand_search with the question, then with two or three rephrasings: synonyms, \
narrower terms, or another language if the vault may hold material in it.
2. Open the most promising hits with amperstand_get_doc before relying on them; snippets can \
mislead. Use amperstand_related_docs to widen from a strong hit.
3. Use mode="keyword" for exact phrases, names and quoted strings. Set rerank=true only for a \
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
        response_format: Fmt = "markdown",
    ) -> str:
        """Search the vault and return matching document sections with doc_id, snippet, score and a link.

        Results are sections, so one document can appear more than once. Read a hit in full with
        amperstand_get_doc before quoting it. If semantic search is unavailable on the server, hybrid
        mode answers with keyword-only results and says so.
        """
        try:
            data = await client.search(query, mode=mode, limit=limit, rerank=rerank and mode == "hybrid")
        except VaultError as exc:
            raise ToolError(str(exc)) from exc
        return format_hits(
            data,
            heading=f'## Vault search: "{query}" ({mode})',
            client=client,
            fmt=response_format,
            empty_hint="Try other wording, another language, or mode='keyword' for exact phrases.",
        )

    @mcp.tool(title="Read a document", annotations=READ_ONLY)
    async def amperstand_get_doc(
        doc_id: DocId,
        offset: Annotated[int, Field(ge=0, description="Character offset into the body, for paging long documents.")] = 0,
        max_chars: Annotated[int, Field(ge=500, le=100_000, description="Maximum body characters to return.")] = 20_000,
        response_format: Fmt = "markdown",
    ) -> str:
        """Read one document: title, source URL, type, capture date, tags and the Markdown body.

        Long bodies are returned in pages of max_chars; the result says which offset to request next.
        """
        try:
            doc = await client.get_doc(doc_id)
        except VaultError as exc:
            raise ToolError(str(exc)) from exc
        return format_doc(doc, offset=offset, max_chars=max_chars, client=client, fmt=response_format)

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
            Field(description="Only documents changed after this ISO 8601 date or time, e.g. 2026-11-01."),
        ] = None,
        cursor: Annotated[str | None, Field(description="next_cursor from a previous call, for the next page.")] = None,
        response_format: Fmt = "markdown",
    ) -> str:
        """List documents newest first, with id, title, type, capture date and source URL. Pages with cursor."""
        try:
            data = await client.list_docs(limit=limit, order=order, since=since, cursor=cursor)
        except VaultError as exc:
            raise ToolError(str(exc)) from exc
        return format_list(data, client=client, fmt=response_format)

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
