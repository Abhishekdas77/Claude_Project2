"""Evidence rendering for the LLM prompt + parsing (used by the offline mock). One module so the two stay in sync."""
from __future__ import annotations

import re
from typing import Any

TRIPLE_HDR = "## Verified triples"
CHUNK_HDR = "## Source chunks"
RELATIONS = ("INTERACTS_WITH", "INHIBITS_ENZYME", "INDUCES_ENZYME", "METABOLIZED_BY", "REQUIRES_DOSE_ADJUSTMENT", "REQUIRES_PRIOR_AUTH",
             "CONTRAINDICATED_IN", "TREATS", "GOVERNED_BY", "HAS_ADVERSE_EFFECT")
TRIPLE_RE = re.compile(r"^- (?P<head>.+?) (?P<rel>" + "|".join(RELATIONS) + r") (?P<tail>.+?) (?P<handle>\[Source: [^|\]]+\|[^\]]+\])\s*$")
CHUNK_RE = re.compile(r"^### (?P<handle>\[Source: [^|\]]+\|[^\]]+\])(?: (?P<section>.*))?$")


def triple_handle(t: dict[str, Any]) -> str | None:
    """First '[Source: Doc_ID | Edge_ID]' handle of a retrieved triple (None => uncitable, so it is dropped)."""
    if t.get("sources"):
        return t["sources"][0]
    return f"[Source: {t['doc_ids'][0]} | {t['edge_id']}]" if t.get("doc_ids") else None


def render_triple(t: dict[str, Any]) -> str:
    return f"- {t.get('head_name') or t['head']} {t['relation']} {t.get('tail_name') or t['tail']} {triple_handle(t)}"


def render_chunk(c: dict[str, Any]) -> str:
    return f"### [Source: {c['doc_id']} | {c['chunk_id']}] {c.get('section') or ''}".rstrip() + f"\n{c['text'].strip()}"


def render_context(triples: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> str:
    parts = [TRIPLE_HDR, *map(render_triple, triples)] if triples else []
    if chunks:
        parts += [CHUNK_HDR, *map(render_chunk, chunks)]
    return "\n".join(parts)


def parse_context(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    triples, chunks, cur = [], [], None
    for line in text.splitlines():
        if (m := TRIPLE_RE.match(line)):
            triples.append({**m.groupdict(), "hop": 1})
        elif (m := CHUNK_RE.match(line)):
            cur = {"handle": m["handle"], "section": m["section"] or "", "lines": []}
            chunks.append(cur)
        elif cur is not None and not line.startswith("## "):
            cur["lines"].append(line)
        elif line.startswith("## "):
            cur = None
    for c in chunks:
        c["text"] = "\n".join(c.pop("lines")).strip()
    return triples, chunks
