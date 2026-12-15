"""mcp-clinical-terminology: ICD-10 / RxNorm / canonical-entity lookup over data/terminology (synthetic subset).

    python -m src.mcp_servers.clinical_terminology [--transport stdio|streamable-http --port 8101]
"""
from __future__ import annotations

import re
from typing import Any

from mcp.server.fastmcp import FastMCP
from rapidfuzz import fuzz, process

from src.mcp_servers.common import check_text, run_cli
from src.pipelines.ingest.entity_resolver import (
    EntityResolver, TerminologyEntry, get_default_resolver, normalize_text,
)

NOTE = "Synthetic hackathon terminology subset; not a complete or authoritative code set."
ICD_PREFIX = re.compile(r"^\s*(?:icd-?10(?:-cm)?)\s*[:#]?\s*", re.I)
RX_PREFIX = re.compile(r"^\s*(?:rxnorm|rxcui)\s*[:#]?\s*", re.I)
ICD_CODE = re.compile(r"^[A-TV-Z]\d{2}(?:\.\w{1,4})?$", re.I)


def _entry(e: TerminologyEntry, system: str | None = None) -> dict[str, Any]:
    return {"node_id": e.node_id, "type": e.type, "name": e.name, "aliases": e.aliases, "codes": e.codes,
            "description": e.description, **({"code": e.codes.get(system)} if system else {})}


class TerminologyService:
    def __init__(self, resolver: EntityResolver | None = None) -> None:
        self.r = resolver or get_default_resolver()

    def _candidates(self, text: str, system: str | None, limit: int = 3) -> list[dict[str, Any]]:
        pool: dict[str, str] = {}
        for e in self.r.entries.values():
            if system and system not in e.codes:
                continue
            for surface in (e.name, *e.aliases):
                pool[normalize_text(surface)] = e.node_id
        hits = process.extract(normalize_text(text), list(pool), scorer=fuzz.WRatio, limit=limit * 2, score_cutoff=60)
        out, seen = [], set()
        for alias, score, _ in hits:
            nid = pool[alias]
            if nid not in seen:
                seen.add(nid)
                out.append({**_entry(self.r.entries[nid], system), "score": round(score / 100, 3), "matched_alias": alias})
        return out[:limit]

    def _lookup(self, query: str, system: str, prefix: re.Pattern[str], is_code) -> dict[str, Any]:
        q = check_text(query, "query")
        bare = prefix.sub("", q).strip()
        base: dict[str, Any] = {"query": q, "system": system, "note": NOTE}
        if is_code(bare):
            nid = self.r.resolve_code(system, bare)
            if nid:
                return {**base, "found": True, "method": "code", "score": 1.0, "match": _entry(self.r.entries[nid], system), "candidates": []}
            # category-level ICD-10 prefix (e.g. "I48" -> I48.91)
            if system == "icd10":
                pref = [e for e in self.r.entries.values() if e.codes.get("icd10", "").upper().startswith(bare.upper())]
                if pref:
                    return {**base, "found": False, "method": "prefix", "score": 0.0, "match": None,
                            "candidates": [_entry(e, system) for e in pref[:5]]}
            return {**base, "found": False, "method": "code", "score": 0.0, "match": None, "candidates": []}
        res = self.r.resolve(bare)
        if res.node_id and system in self.r.entries[res.node_id].codes:
            return {**base, "found": True, "method": res.method, "score": res.score,
                    "match": _entry(self.r.entries[res.node_id], system), "candidates": []}
        return {**base, "found": False, "method": "none", "score": 0.0, "match": None, "candidates": self._candidates(bare, system)}

    def lookup_icd10(self, query: str) -> dict[str, Any]:
        return self._lookup(query, "icd10", ICD_PREFIX, lambda s: bool(ICD_CODE.match(s)))

    def lookup_rxnorm(self, query: str) -> dict[str, Any]:
        return self._lookup(query, "rxnorm", RX_PREFIX, lambda s: s.isdigit())

    def resolve(self, term: str) -> dict[str, Any]:
        t = check_text(term, "term")
        res = self.r.resolve(t)
        if res.node_id:
            return {"term": t, "resolved": True, "method": res.method, "score": res.score,
                    "entity": _entry(self.r.entries[res.node_id]), "candidates": [], "note": NOTE}
        return {"term": t, "resolved": False, "method": "none", "score": 0.0, "entity": None,
                "provisional_node_id": self.r.canonical_id(t), "candidates": self._candidates(t, None), "note": NOTE}


def build_server(host: str = "127.0.0.1", port: int = 8101, service: TerminologyService | None = None) -> FastMCP:
    svc = service or TerminologyService()
    mcp = FastMCP("mcp-clinical-terminology", host=host, port=port,
                  instructions="Look up ICD-10 / RxNorm codes and resolve brand/generic/code mentions to one canonical node id.")

    @mcp.tool()
    def lookup_icd10(query: str) -> dict[str, Any]:
        """Look up an ICD-10 code (e.g. 'I48.91', 'ICD-10 N18.9', or category 'I48') or a condition name/alias (e.g. 'AFib')."""
        return svc.lookup_icd10(query)

    @mcp.tool()
    def lookup_rxnorm(query: str) -> dict[str, Any]:
        """Look up a drug by RxNorm code (e.g. '11289', 'RxNorm:11289') or by brand/generic name (e.g. 'Coumadin')."""
        return svc.lookup_rxnorm(query)

    @mcp.tool()
    def resolve_canonical_entity(term: str) -> dict[str, Any]:
        """Resolve any drug/condition/enzyme/policy mention (brand, generic, ICD-10, RxNorm, abbreviation) to its canonical node id."""
        return svc.resolve(term)

    return mcp


def main(argv: list[str] | None = None) -> None:
    run_cli("mcp-clinical-terminology", build_server, 8101, argv)


if __name__ == "__main__":
    main()
