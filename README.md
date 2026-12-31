# amperstand-mcp

MCP server for an [Amperstand](https://github.com/zkid18/amperstand-core) vault. Any MCP client (Claude Code, Claude Desktop, Cursor) can search the vault, read documents in full and find related ones, citing documents by id.

It talks to the vault server's HTTP API with your API key. It runs locally over stdio and needs no changes on the server. To use the vault from claude.ai, the mobile apps or Cowork, with your computer off, put the [remote server](REMOTE.md) next to the vault.

## Tools

| Tool | What it does |
| --- | --- |
| `amperstand_search` | Search in `hybrid` (default), `keyword` or `semantic` mode, limited by `since`, `until`, `author` and `type`. One result per document, with title, author, date, best passage and a web UI link. `prefer_recent` lets newer documents move up, `offset` pages, `rerank: true` re-scores hybrid results for precision. |
| `amperstand_get_doc` | Read one document: metadata and Markdown body, paged by `offset` / `max_chars`. `plain_text: true` leaves out images and link addresses, which in newsletters can be most of the text. |
| `amperstand_related_docs` | Documents similar in meaning to a given one. |
| `amperstand_list_recent` | Newest documents by capture or update time, filtered by `captured_since`, `captured_until`, `author`, `type` and `since` (last change), paged by `cursor`. |
| `amperstand_list_authors` | Who the vault holds, with the number of documents and the newest date. |
| `amperstand_sync_status` | Whether each mailbox and RSS feed is still bringing things in. |

Every tool is read-only and takes `response_format: "markdown" | "json"`.

The `amperstand_research` prompt takes a question and tells the model how to search the vault from several angles and cite what it finds.

Hybrid search asks the server for keyword-only results when semantic search is unavailable, and labels them as such. With `rerank: true`, a request can take 20–60 seconds on a small CPU-only server; the tool waits up to 120 seconds.

### Which server version

Works with any `amperstand-core`. Filters, `keyword` mode without syntax errors and the author list need [zkid18/amperstand-core#10](https://github.com/zkid18/amperstand-core/pull/10); the sync status needs [#11](https://github.com/zkid18/amperstand-core/pull/11). An older server ignores filters it doesn't know. The tools notice, and say on top of the results that they aren't filtered.

## Install

Requires Python 3.10+.

```bash
uv tool install git+https://github.com/zkid18/amperstand-mcp
# or: pipx install git+https://github.com/zkid18/amperstand-mcp
```

This puts `amperstand-mcp` on your `PATH`. From a checkout, `uv tool install .` does the same; reinstall with `--reinstall` to pick up changes.

## Configure

| Variable | Value |
| --- | --- |
| `AMPERSTAND_URL` | The vault server, e.g. `https://vault.example.com` |
| `AMPERSTAND_API_KEY` | The server's API key |

The server exits with status 2 and a message on stderr if either is missing. The key travels in the `Authorization` header, so use an `https://` URL whenever the client and server are on different machines.

## Connect a client

**Claude Code.** For one project, add `.mcp.json` at the project root; Claude Code expands `${VAR}` from your environment, so the key stays out of the file:

```json
{
  "mcpServers": {
    "amperstand": {
      "command": "amperstand-mcp",
      "env": {
        "AMPERSTAND_URL": "https://vault.example.com",
        "AMPERSTAND_API_KEY": "${AMPERSTAND_API_KEY}"
      }
    }
  }
}
```

For every project, register it once; this stores the values in your Claude Code config:

```bash
claude mcp add amperstand --scope user \
  -e AMPERSTAND_URL=https://vault.example.com \
  -e AMPERSTAND_API_KEY="$AMPERSTAND_API_KEY" \
  -- amperstand-mcp
```

**Claude Desktop and Cursor.** Add the same `amperstand` entry under `mcpServers` in `claude_desktop_config.json` or `~/.cursor/mcp.json`, with the key written out in `env`. Desktop apps may not see your shell's `PATH`: if the server fails to start, set `command` to the full path from `which amperstand-mcp`.

## Development

```bash
uv venv && uv pip install -e '.[test]'
.venv/bin/pytest
```

The tests run a real MCP client against the server in-process, with the vault replaced by a mock HTTP transport.
