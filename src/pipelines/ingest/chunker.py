"""Entity-aware semantic chunker (tiktoken cl100k_base, default 500 tokens / 50 overlap).

Rules
- Chunks never cross section boundaries; every chunk starts with its section header.
- A dosage table and its adjacent contraindication/warning paragraph form one atomic
  unit and are kept in the same chunk when they fit (hard-split by lines only when a
  unit alone exceeds the budget).
- Total chunk size (header + overlap prefix + body) <= chunk_size tokens.
- Overlap = trailing <= chunk_overlap tokens of the previous chunk's body (same
  section), snapped to a word boundary. Skipped after an atomic table chunk.
- Bi-directional pointers: Chunk.entity_ids (chunk -> entities) and
  ChunkIndex.entity_to_chunks (entity -> chunks); `validate_pointers` checks both.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from src.config import Settings, get_settings
from src.pipelines.ingest.entity_resolver import EntityResolver, get_default_resolver
from src.pipelines.ingest.models import Chunk, Document, Section
from src.pipelines.ingest.tokens import count_tokens, decode, encode, tail_tokens

WARNING_RE = re.compile(
    r"^\s*(?:[-*>]\s*)?(?:\*\*)?(?:boxed\s+)?(?:warnings?|contraindications?|contraindicated|caution|precautions?)\b",
    re.I,
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _is_table(block: str) -> bool:
    lines = [ln for ln in block.splitlines() if ln.strip()]
    return len(lines) >= 2 and all(ln.lstrip().startswith("|") for ln in lines)


def _is_warning(block: str) -> bool:
    return bool(WARNING_RE.match(block))


@dataclass
class _Unit:
    text: str
    atomic: bool = False  # table (+ warning) group


def _units(section_text: str) -> list[_Unit]:
    blocks = [b.strip("\n") for b in re.split(r"\n\s*\n", section_text) if b.strip()]
    units: list[_Unit] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if _is_table(b):
            group = [b]
            # warning directly before the table (already emitted as its own unit) is pulled in
            if units and not units[-1].atomic and _is_warning(units[-1].text):
                group.insert(0, units.pop().text)
            j = i + 1
            while j < len(blocks) and _is_warning(blocks[j]):
                group.append(blocks[j])
                j += 1
            units.append(_Unit("\n\n".join(group), atomic=True))
            i = j
        else:
            units.append(_Unit(b))
            i += 1
    return units


def _hard_split(text: str, max_tokens: int) -> list[str]:
    toks = encode(text)
    return [decode(toks[i : i + max_tokens]) for i in range(0, len(toks), max_tokens)]


def _split_oversized(unit: _Unit, max_tokens: int) -> list[_Unit]:
    """Split a unit that cannot fit in one chunk: by line (tables) / sentence, then by tokens."""
    if unit.atomic:
        parts, sep = [ln for ln in unit.text.splitlines() if ln.strip()], "\n"
    else:
        parts, sep = SENT_SPLIT_RE.split(unit.text), " "
    out: list[str] = []
    cur = ""
    for p in parts:
        if count_tokens(p) > max_tokens:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(_hard_split(p, max_tokens))
            continue
        cand = f"{cur}{sep}{p}" if cur else p
        if count_tokens(cand) <= max_tokens:
            cur = cand
        else:
            out.append(cur)
            cur = p
    if cur:
        out.append(cur)
    return [_Unit(t, atomic=False) for t in out]  # fragments are no longer whole tables


@dataclass
class ChunkIndex:
    chunks: list[Chunk] = field(default_factory=list)
    entity_to_chunks: dict[str, list[str]] = field(default_factory=dict)

    def by_id(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in self.chunks}


def make_chunk_id(doc_id: str, section_index: int, index_in_section: int) -> str:
    h = hashlib.sha1(f"{doc_id}|{section_index}|{index_in_section}".encode()).hexdigest()[:8]
    return f"{doc_id}::s{section_index}c{index_in_section}::{h}"


class EntityAwareChunker:
    def __init__(
        self,
        resolver: EntityResolver | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        settings: Settings | None = None,
    ) -> None:
        s = settings or get_settings()
        self.chunk_size = chunk_size if chunk_size is not None else s.chunk_size
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else s.chunk_overlap
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")
        self.resolver = resolver or get_default_resolver()

    # ---- public ----
    def chunk_documents(self, docs: list[Document]) -> ChunkIndex:
        index = ChunkIndex()
        for d in docs:
            for c in self._chunk_doc(d):
                index.chunks.append(c)
        for c in index.chunks:
            for eid in c.entity_ids:
                index.entity_to_chunks.setdefault(eid, []).append(c.chunk_id)
        return index

    def chunk_document(self, doc: Document) -> ChunkIndex:
        return self.chunk_documents([doc])

    # ---- internals ----
    def _chunk_doc(self, doc: Document) -> list[Chunk]:
        out: list[Chunk] = []
        for si, sec in enumerate(doc.sections):
            out.extend(self._chunk_section(doc, si, sec))
        return out

    def _header_line(self, sec: Section) -> str:
        return f"{'#' * max(1, min(sec.level, 6))} {sec.header}".strip()

    def _chunk_section(self, doc: Document, si: int, sec: Section) -> list[Chunk]:
        header = self._header_line(sec)
        header_toks = count_tokens(header + "\n")
        if header_toks + self.chunk_overlap + 8 >= self.chunk_size:
            raise ValueError(f"section header too long for chunk_size: {sec.header[:60]!r}")

        bodies: list[tuple[str, bool, str]] = []  # (body, atomic, overlap_text)
        cur_units: list[_Unit] = []
        prev_body, prev_atomic, pending_overlap = "", False, ""

        def room_for(overlap_text: str) -> int:
            ov = count_tokens(overlap_text + "\n\n") if overlap_text else 0
            return self.chunk_size - header_toks - ov - 2  # 2 = BPE boundary-merge safety margin

        def flush() -> None:
            nonlocal cur_units, prev_body, prev_atomic
            if not cur_units:
                return
            body = "\n\n".join(u.text for u in cur_units)
            bodies.append((body, any(u.atomic for u in cur_units), pending_overlap))
            prev_body, prev_atomic = body, cur_units[-1].atomic
            cur_units = []

        queue = _units(sec.text)
        while queue:
            unit = queue.pop(0)
            if not cur_units:  # starting a fresh chunk: decide its overlap prefix
                pending_overlap = (
                    tail_tokens(prev_body, self.chunk_overlap)
                    if prev_body and not prev_atomic and self.chunk_overlap > 0
                    else ""
                )
            room = room_for(pending_overlap)
            cand = "\n\n".join([u.text for u in cur_units] + [unit.text])
            if count_tokens(cand) <= room:
                cur_units.append(unit)
            elif cur_units:  # close current chunk, retry unit in a fresh one
                flush()
                queue.insert(0, unit)
            else:  # unit alone exceeds an empty chunk -> split it
                queue = _split_oversized(unit, room) + queue
        flush()

        chunks: list[Chunk] = []
        for k, (body, atomic, overlap_text) in enumerate(bodies):
            parts = [header] + ([overlap_text] if overlap_text else []) + [body]
            text = "\n".join([parts[0], "\n\n".join(parts[1:])]) if len(parts) > 1 else header
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(doc.doc_id, si, k),
                    doc_id=doc.doc_id,
                    tenant_id=doc.tenant_id,
                    section_header=sec.header,
                    section_index=si,
                    index_in_section=k,
                    text=text,
                    token_count=count_tokens(text),
                    overlap_tokens=count_tokens(overlap_text) if overlap_text else 0,
                    atomic=atomic,
                    entity_ids=self.resolver.entity_ids_in(text),
                    metadata=dict(sec.metadata) if k == 0 else {},
                )
            )
        return chunks


def validate_pointers(index: ChunkIndex) -> list[str]:
    """Return a list of pointer-integrity violations (empty == consistent)."""
    errs: list[str] = []
    by_id = index.by_id()
    if len(by_id) != len(index.chunks):
        errs.append("duplicate chunk_id")
    for c in index.chunks:
        for e in c.entity_ids:
            if c.chunk_id not in index.entity_to_chunks.get(e, []):
                errs.append(f"{c.chunk_id} -> {e} missing reverse pointer")
    for e, cids in index.entity_to_chunks.items():
        for cid in cids:
            if cid not in by_id:
                errs.append(f"{e} -> {cid} dangling chunk")
            elif e not in by_id[cid].entity_ids:
                errs.append(f"{e} -> {cid} missing forward pointer")
    return errs
