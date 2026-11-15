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

# Fields of a doc that carry no meaning for a reader.
_DOC_NOISE = {"body", "content_hash", "body_hash", "path", "captured", "updated"}


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _when(ts: str | None) -> str:
    """'2026-11-12T08:41:09.123Z' -> '2026-11-12 08:41'."""
    return ts[:16].replace("T", " ") if ts else "?"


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
    data: dict[str, Any], *, heading: str, client: VaultClient, fmt: ResponseFormat, empty_hint: str
) -> str:
    hits = data.get("results") or []
    meta = data.get("meta")
    if fmt == "json":
        return _dumps(
            {
                "count": len(hits),
                "results": [{**h, "url": client.doc_url(h["doc_id"])} for h in hits],
                "meta": meta,
            }
        )
    if not hits:
        return f"{heading}\n\nNo results. {empty_hint}"
    lines = [f"{heading} — {len(hits)} result{'s' if len(hits) != 1 else ''}, best first", ""]
    for i, h in enumerate(hits, 1):
        title = clean(h.get("section_title")) or "(untitled section)"
        lines.append(f"{i}. **{title}** — `{h['doc_id']}`")
        path = _section_path(h.get("section_path") or [])
        if len(path) > 1:
            lines.append(f"   Section: {' › '.join(path)}")
        snippet = clean(h.get("snippet"))
        if snippet:
            lines.append(f"   > {snippet}")
        lines.append(f"   {client.doc_url(h['doc_id'])}")
    meta_line = _meta_line(meta)
    if meta_line:
        lines += ["", meta_line]
    return "\n".join(lines)


def format_doc(doc: dict[str, Any], *, offset: int, max_chars: int, client: VaultClient, fmt: ResponseFormat) -> str:
    body = doc.get("body") or ""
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
        return _dumps({"count": len(items), "items": slim, "next_cursor": cursor, "has_more": bool(cursor)})
    if not items:
        return "No documents match."
    lines = [f"{len(items)} document{'s' if len(items) != 1 else ''}", ""]
    for it in items:
        kind = it.get("content_type") or it.get("type") or "doc"
        line = f"- **{it.get('title') or '(untitled)'}** — `{it['id']}` · {kind} · captured {_when(it.get('captured_at'))}"
        if it.get("source"):
            line += f" · {it['source']}"
        lines.append(line)
    if cursor:
        lines += ["", f"_More available: call amperstand_list_recent with cursor=\"{cursor}\"._"]
    return "\n".join(lines)
