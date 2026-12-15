"""Canonical medical entity resolution.

brand / generic / ICD-10 / RxNorm  ->  one canonical node_id (e.g. DRUG:warfarin).
Order: code lookup -> exact alias -> fuzzy (rapidfuzz). `find_entities` scans free
text for known aliases/codes (used by the chunker for chunk<->entity pointers).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process

DEFAULT_TERMINOLOGY_DIR = Path(__file__).resolve().parents[3] / "data" / "terminology"

ICD10_RE = re.compile(r"^[A-TV-Z]\d{2}(?:\.\w{1,4})?$", re.I)
CODE_PREFIX_RE = re.compile(
    r"^(?:(?P<sys>rxnorm|rxcui|icd-?10(?:-cm)?)\s*[:#]?\s*)?(?P<code>[A-Za-z]?\d[\w.]*)$", re.I
)
# dose / form noise stripped before matching a mention ("Coumadin 5 mg tablets")
NOISE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?|iu|%)\b|\b(?:tablets?|tabs?|capsules?|caps?|injection|oral|solution)\b",
    re.I,
)

FUZZY_THRESHOLD = 88.0
FUZZY_MIN_LEN = 5


class TerminologyEntry(BaseModel):
    node_id: str
    type: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    codes: dict[str, str] = Field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class Resolution:
    node_id: str | None
    method: Literal["code", "exact", "fuzzy", "none"]
    score: float = 0.0
    matched: str = ""

    @property
    def resolved(self) -> bool:
        return self.node_id is not None


@dataclass(frozen=True)
class EntityMention:
    node_id: str
    surface: str
    start: int
    end: int


def normalize_text(s: str) -> str:
    s = NOISE_RE.sub(" ", s.lower())
    s = re.sub(r"[^\w\s.]", " ", s).replace("_", " ")
    return re.sub(r"\s+", " ", s).strip(" .")


def _norm_code(system: str, code: str) -> str:
    code = code.strip().upper()
    return code if system == "rxnorm" else code.replace(" ", "")


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "unknown"


class EntityResolver:
    def __init__(self, entries: list[TerminologyEntry]) -> None:
        self.entries: dict[str, TerminologyEntry] = {}
        self._alias: dict[str, str] = {}  # normalized alias -> node_id
        self._codes: dict[tuple[str, str], str] = {}
        # case-sensitive short abbreviations (AF, CKD, ASA...) to avoid false hits
        self._abbrev: dict[str, str] = {}
        for e in entries:
            if e.node_id in self.entries:
                raise ValueError(f"duplicate node_id {e.node_id}")
            self.entries[e.node_id] = e
            for surface in [e.name, *e.aliases]:
                n = normalize_text(surface)
                if not n:
                    continue
                prev = self._alias.get(n)
                if prev and prev != e.node_id:
                    raise ValueError(f"alias {surface!r} maps to both {prev} and {e.node_id}")
                self._alias[n] = e.node_id
                if len(surface) <= 4 and surface.isupper():
                    self._abbrev[surface] = e.node_id
            for system, code in e.codes.items():
                self._codes[(system, _norm_code(system, code))] = e.node_id
        self._fuzzy_choices = [a for a in self._alias if len(a) >= FUZZY_MIN_LEN]
        self._build_scanners()

    # ---------- loading ----------
    @classmethod
    def from_dir(cls, path: str | Path = DEFAULT_TERMINOLOGY_DIR) -> "EntityResolver":
        entries: list[TerminologyEntry] = []
        files = sorted(Path(path).glob("*.json"))
        if not files:
            raise FileNotFoundError(f"no terminology json files in {path}")
        for f in files:
            raw = json.loads(f.read_text(encoding="utf-8"))
            entries += [TerminologyEntry(**e) for e in raw["entries"]]
        return cls(entries)

    # ---------- resolve a single mention ----------
    def resolve_code(self, system: str, code: str) -> str | None:
        system = system.lower()
        if "rx" in system:
            key = "rxnorm"
        elif "icd" in system:
            key = "icd10"
        else:
            return None
        return self._codes.get((key, _norm_code(key, code)))

    def resolve(self, mention: str) -> Resolution:
        text = mention.strip()
        if not text:
            return Resolution(None, "none")
        # 1. codes ("RxNorm:11289", "ICD-10 I48.91", "I48.91", "11289")
        m = CODE_PREFIX_RE.match(text)
        if m:
            sys_, code = (m.group("sys") or "").lower(), m.group("code")
            systems = [sys_] if sys_ else (["rxnorm"] if code.isdigit() else ["icd10"] if ICD10_RE.match(code) else [])
            for s in systems:
                nid = self.resolve_code(s, code)
                if nid:
                    return Resolution(nid, "code", 1.0, code)
        # 2. exact alias (case-sensitive abbreviations first)
        if text in self._abbrev:
            return Resolution(self._abbrev[text], "exact", 1.0, text)
        norm = normalize_text(text)
        if norm in self._alias:
            return Resolution(self._alias[norm], "exact", 1.0, norm)
        # 3. fuzzy
        if len(norm) >= FUZZY_MIN_LEN and self._fuzzy_choices:
            hit = process.extractOne(norm, self._fuzzy_choices, scorer=fuzz.ratio, score_cutoff=FUZZY_THRESHOLD)
            if hit:
                alias, score, _ = hit
                return Resolution(self._alias[alias], "fuzzy", round(score / 100, 3), alias)
        return Resolution(None, "none")

    def canonical_id(self, mention: str) -> str:
        """node_id, or a provisional UNRESOLVED:<slug> id."""
        r = self.resolve(mention)
        return r.node_id or f"UNRESOLVED:{slugify(normalize_text(mention) or mention)}"

    def get(self, node_id: str) -> TerminologyEntry | None:
        return self.entries.get(node_id)

    # ---------- scan free text ----------
    def _build_scanners(self) -> None:
        ci = sorted((a for a in self._alias if a not in {normalize_text(x) for x in self._abbrev}), key=len, reverse=True)
        self._ci_re = re.compile(
            r"(?<![\w-])(" + "|".join(re.escape(a).replace(r"\ ", r"[\s-]+") for a in ci) + r")(?![\w-])", re.I
        ) if ci else None
        ab = sorted(self._abbrev, key=len, reverse=True)
        self._ab_re = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, ab)) + r")(?![\w-])") if ab else None
        self._code_re = re.compile(
            r"(?<![\w.])(?:(?:RxNorm|RXCUI)\s*[:#]?\s*(?P<rx>\d{2,8})|(?P<icd>[A-TV-Z]\d{2}(?:\.\w{1,4})?))(?![\w])", re.I
        )

    def find_entities(self, text: str) -> list[EntityMention]:
        """All known entity mentions in text, ordered by position, non-overlapping."""
        found: list[EntityMention] = []
        if self._ci_re:
            for m in self._ci_re.finditer(text):
                nid = self._alias.get(normalize_text(m.group(1)))
                if nid:
                    found.append(EntityMention(nid, m.group(1), m.start(), m.end()))
        if self._ab_re:
            for m in self._ab_re.finditer(text):
                found.append(EntityMention(self._abbrev[m.group(1)], m.group(1), m.start(), m.end()))
        for m in self._code_re.finditer(text):
            if m.group("rx"):
                nid = self.resolve_code("rxnorm", m.group("rx"))
            else:
                nid = self.resolve_code("icd10", m.group("icd"))
            if nid:
                found.append(EntityMention(nid, m.group(0), m.start(), m.end()))
        found.sort(key=lambda e: (e.start, -(e.end - e.start)))
        out: list[EntityMention] = []
        last_end = -1
        for e in found:
            if e.start >= last_end:
                out.append(e)
                last_end = e.end
        return out

    def entity_ids_in(self, text: str) -> list[str]:
        seen: dict[str, None] = {}
        for m in self.find_entities(text):
            seen.setdefault(m.node_id)
        return list(seen)


@lru_cache(maxsize=1)
def get_default_resolver() -> EntityResolver:
    return EntityResolver.from_dir()
