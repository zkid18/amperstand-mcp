"""Render vault API responses as Markdown (for reading) or JSON (for processing)."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from .client import VaultClient

ResponseFormat = Literal["markdown", "json"]

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
# A link cut off by the snippet window: `[text](https://…` with no closing paren.
_OPEN_LINK = re.compile(r"\[([^\]]*)\]\(\S*")
_MARKUP = re.compile(r"</?mark>|\*\*|__")
# Tracking URLs and link fragments cut mid-way by the snippet window.
_INVISIBLE = re.compile("[\u034f\u00ad\u200b-\u200f\u2060\ufeff]")
_LONG_TOKEN = re.compile(r"\S{60,}")


def clean(text: str | None) -> str:
    """Strip markup that costs tokens without carrying meaning: images, link targets, highlight tags."""
    if not text:
        return ""
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _OPEN_LINK.sub(r"\1", text)
    text = _MARKUP.sub("", text)
    text = _LONG_TOKEN.sub("…", text)
    text = " ".join(text.split())
    return "" if not text.strip("… ") else text


def _section_path(path: list[str]) -> list[str]:
    """Clean segments and drop consecutive repeats (the doc title often appears twice)."""
    out: list[str] = []
    for seg in (clean(s) for s in path):
        if seg and (not out or out[-1] != seg):
            out.append(seg)
    return out


def plain(text: str) -> str:
    """Markdown without images and link addresses. In a newsletter those are often most of the text."""
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", _LINK.sub(r"\1", text))  # twice: a linked image leaves its link behind
    text = _INVISIBLE.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# Fields of a doc that carry no meaning for a reader.
_DOC_NOISE = {"body", "content_hash", "body_hash", "path", "captured", "updated"}


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _when(ts: str | None) -> str:
    """'2026-11-12T08:41:09.123Z' -> '2026-11-12 08:41'."""
    return ts[:16].replace("T", " ") if ts else "?"


# Options whose loss means the results aren't narrowed down.
_FILTERS = {"since", "until", "captured_since", "captured_until", "author", "type"}


def _not_applied(data: dict[str, Any]) -> list[str]:
    """Warnings for the top of an answer: options the server ignored, a short page."""
    out = []
    names = data.get("not_applied")
    if names:
        line = f"**This vault server ignored {', '.join(names)}.**"
        if _FILTERS & set(names):
            line += " The results are not filtered by them: check the dates, authors and types below yourself."
        out += [line + " The operator can update amperstand-core to get them.", ""]
    if data.get("note"):
        out += [f"_{data['note']}_", ""]
    return out


def _about(item: dict[str, Any]) -> str:
    """'Ann Lee · 2026-11-12 · newsletter'"""
    author = item.get("author") or (item.get("extra") or {}).get("author")
    kind = item.get("type") or item.get("content_type")
    day = (item.get("captured_at") or "")[:10]
    return " · ".join(str(v) for v in (author, day, kind) if v)


def _meta_line(meta: dict[str, Any] | None) -> str:
    if not meta:
        return ""
    parts = []
    if meta.get("embed_provider"):
        parts.append(f"embeddings: {meta['embed_provider']}/{meta.get('embed_model') or '?'}")
    if meta.get("rerank_requested"):
        parts.append(f"rerank: {'applied' if meta.get('rerank_applied') else 'NOT applied'}")
    if meta.get("fallback"):
        parts.append(f"fell back to {meta['fallback']} (keyword-only results)")
    line = f"_{'; '.join(parts)}_" if parts else ""
    if meta.get("warnings"):
        line += "\n_Warnings: " + "; ".join(meta["warnings"]) + "_"
    return line


def format_hits(
    data: dict[str, Any],
    *,
    heading: str,
    client: VaultClient,
    fmt: ResponseFormat,
    empty_hint: str,
    offset: int = 0,
) -> str:
    hits = data.get("results") or []
    meta = data.get("meta")
    if fmt == "json":
        return _dumps(
            {
                "count": len(hits),
                "results": [{**h, "url": client.doc_url(h["doc_id"])} for h in hits],
                "meta": meta,
                "has_more": bool(data.get("has_more")),
                "not_applied": data.get("not_applied") or [],
                "note": data.get("note"),
            }
        )
    if not hits:
        return "\n".join([heading, "", *_not_applied(data), f"No results. {empty_hint}"])
    lines = [f"{heading} — {len(hits)} result{'s' if len(hits) != 1 else ''}, best first", "", *_not_applied(data)]
    for i, h in enumerate(hits, offset + 1):
        path = _section_path([*(h.get("section_path") or []), h.get("section_title") or ""])
        title = clean(h.get("title")) or (path[0] if path else "(untitled)")
        lines.append(f"{i}. **{title}** — `{h['doc_id']}`")
        about = _about(h)
        if h.get("matches", 1) > 1:
            about += f"{' · ' if about else ''}{h['matches']} matching sections"
        if about:
            lines.append(f"   {about}")
        if path and path[0] == title:
            path = path[1:]
        if path:
            lines.append(f"   Section: {' › '.join(path)}")
        snippet = clean(h.get("snippet"))
        if snippet:
            lines.append(f"   > {snippet}")
        lines.append(f"   {client.doc_url(h['doc_id'])}")
    if data.get("has_more"):
        lines += ["", f"_More available: repeat the search with offset={offset + len(hits)}._"]
    meta_line = _meta_line(meta)
    if meta_line:
        lines += ["", meta_line]
    return "\n".join(lines)


def format_doc(
    doc: dict[str, Any],
    *,
    offset: int,
    max_chars: int,
    client: VaultClient,
    fmt: ResponseFormat,
    plain_text: bool = False,
) -> str:
    body = doc.get("body") or ""
    if plain_text:
        body = plain(body)
    total = len(body)
    chunk = body[offset : offset + max_chars]
    end = offset + len(chunk)
    truncated = end < total
    if fmt == "json":
        fields = {k: v for k, v in doc.items() if k not in _DOC_NOISE}
        return _dumps(
            {
                **fields,
                "url": client.doc_url(doc["id"]),
                "body": chunk,
                "body_chars": total,
                "offset": offset,
                "truncated": truncated,
                "next_offset": end if truncated else None,
            }
        )
    lines = [f"# {doc.get('title') or '(untitled)'}", "", f"- id: `{doc['id']}`"]
    author = (doc.get("extra") or {}).get("author")
    if author:
        lines.append(f"- author: {author}")
    if doc.get("source"):
        lines.append(f"- source: {doc['source']}")
    kind = doc.get("content_type") or doc.get("type")
    if kind:
        lines.append(f"- type: {kind}")
    lines.append(f"- captured: {_when(doc.get('captured_at'))}")
    if doc.get("tags"):
        lines.append(f"- tags: {', '.join(doc['tags'])}")
    lines += [f"- view: {client.doc_url(doc['id'])}", ""]
    if offset >= total and total:
        lines.append(f"_offset {offset} is past the end of the body ({total} characters)._")
    else:
        lines.append(chunk)
    if truncated:
        lines += [
            "",
            f"_[Characters {offset}–{end} of {total}. Call amperstand_get_doc with offset={end} for the rest.]_",
        ]
    return "\n".join(lines)


def format_list(data: dict[str, Any], *, client: VaultClient, fmt: ResponseFormat) -> str:
    items = data.get("items") or []
    cursor = data.get("next_cursor")
    if fmt == "json":
        slim = [{k: v for k, v in it.items() if k not in _DOC_NOISE} | {"url": client.doc_url(it["id"])} for it in items]
        return _dumps({"count": len(items), "items": slim, "next_cursor": cursor, "has_more": bool(cursor),
                       "not_applied": data.get("not_applied") or []})
    if not items:
        return "No documents match."
    lines = [f"{len(items)} document{'s' if len(items) != 1 else ''}", "", *_not_applied(data)]
    for it in items:
        kind = it.get("content_type") or it.get("type") or "doc"
        line = f"- **{it.get('title') or '(untitled)'}** — `{it['id']}` · {kind} · captured {_when(it.get('captured_at'))}"
        author = (it.get("extra") or {}).get("author")
        if author:
            line += f" · {author}"
        if it.get("source"):
            line += f" · {it['source']}"
        lines.append(line)
    if cursor:
        lines += ["", f"_More available: call amperstand_list_recent with cursor=\"{cursor}\" and the same filters._"]
    return "\n".join(lines)


def format_authors(data: dict[str, Any], *, fmt: ResponseFormat) -> str:
    items = data.get("items") or []
    if fmt == "json":
        return _dumps({"count": len(items), "items": items})
    if not items:
        return "No authors match."
    return "\n".join(
        [f"{len(items)} author{'s' if len(items) != 1 else ''}, most documents first", ""]
        + [f"- **{a['author']}**: {a['docs']}, newest {(a.get('last_captured') or '?')[:10]}" for a in items]
    )


_NEEDS_A_LOOK = {"failing", "stopped", "quiet", "failed"}


def format_sync(data: dict[str, Any], *, fmt: ResponseFormat) -> str:
    if fmt == "json":
        return _dumps(data)
    lines = ["## Mailboxes", ""]
    for m in data.get("mailboxes") or []:
        name = m["account"] if m.get("mailbox") in (None, "", "INBOX") else f"{m['account']} ({m['mailbox']})"
        flag = "**" if m["state"] in _NEEDS_A_LOOK else ""
        line = (
            f"- {name}: {flag}{m['state']}{flag}, last check {_when(m.get('last_check_at'))}, "
            f"newest mail {_when(m.get('last_message_at'))}, last saved {_when(m.get('last_saved_at'))}"
        )
        # A mailbox that kept failing is reported as stopped; its error is the reason.
        if m["state"] in ("failing", "stopped") and m.get("last_error"):
            at = f" at {_when(m['last_error_at'])}" if m.get("last_error_at") else ""
            line += f". Error{at}: {m['last_error']}"
        if m.get("to_retry"):
            line += f". {m['to_retry']} waiting to be saved again"
        if m.get("gave_up"):
            line += f". {m['gave_up']} could not be saved"
        lines.append(line)
    if len(lines) == 2:
        lines.append("None is being watched.")
    lines += ["", "## RSS feeds", ""]
    feeds = data.get("feeds") or []
    for f in feeds:
        status = f.get("last_status") or "never synced"
        flag = "**" if status in _NEEDS_A_LOOK else ""
        line = f"- {f.get('name') or f['url']}: {flag}{status}{flag}, last sync {_when(f.get('last_sync_at'))}"
        if "last_new_at" in f:
            line += f", last new item {_when(f['last_new_at'])}"
        if f.get("last_error"):
            line += f". Error: {f['last_error']}"
        lines.append(line)
    if not feeds:
        lines.append("None is registered.")
    lines += ["", "## Newest document by type", ""]
    lines += [f"- {t['type'] or '(no type)'}: {_when(t['last_captured'])} ({t['docs']} in all)" for t in data.get("types") or []]
    return "\n".join(lines)
