"""PHI redaction: regex + rule based, tuned for US (HIPAA) and Indian (DISHA / Aadhaar / PAN / ABHA) identifiers.

    scrub_phi(text, known_names=[...]) -> ScrubResult(redacted_text, findings, counts)
    phi_redaction_scrubber            -> the LangChain @tool wrapper

Replacement token: [REDACTED:<TYPE>]. Findings carry type/offsets/method only - NEVER the matched value, so the
tool output is itself safe to log or hand to a model. Detection is heuristic (it errs toward over-redaction);
it complements, and does not replace, access control and minimum-necessary data handling.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from src.tools.context import agent_tool, current_context

PHI_TYPES = ("NAME", "MRN", "SSN", "PHONE", "EMAIL", "DOB", "DATE", "ADDRESS", "POSTAL_CODE",
             "AADHAAR", "PAN", "ABHA", "INSURANCE_ID")
MAX_TEXT_CHARS = 200_000
TOKEN = "[REDACTED:{type}]"


@dataclass(frozen=True)
class RedactionPolicy:
    types: frozenset[str] = frozenset(PHI_TYPES)
    redact_all_dates: bool = False  # default: only birth/admission/discharge/death dates (labelled)

    def describe(self) -> str:
        return (f"{', '.join(sorted(self.types))}; replace each with {TOKEN.format(type='<TYPE>')}"
                + ("; all calendar dates" if self.redact_all_dates else ""))


DEFAULT_POLICY = RedactionPolicy()

_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DATE = (rf"(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}|{_MONTH}\.?\s+\d{{1,2}},?\s+\d{{4}}|\d{{1,2}}\s+{_MONTH}\.?,?\s+\d{{4}})")
_NAME_TOK = r"[A-Z][A-Za-z'’-]{1,}"
_NAME_LABEL = r"(?i:patient(?:\s+name)?|member|subscriber|beneficiary|subject|name|pt|mr|mrs|ms|mx)\b\.?"
_STREET = r"(?:Street|St|Avenue|Ave|Road|Rd|Way|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Place|Pl|Nagar|Marg|Colony)"
_NAME_STOP = {"patient", "name", "number", "record", "id", "unknown", "none", "the", "and", "with", "for", "was", "is", "has",
              "had", "on", "in", "of", "to", "at", "by", "from", "this", "that", "not", "no", "age", "male", "female", "dose"}


@dataclass
class _Pat:
    type: str
    rx: re.Pattern[str]
    group: int = 0
    priority: int = 0
    method: str = "regex"


def _p(type_: str, rx: str, group: int = 0, priority: int = 0, method: str = "regex", flags: int = 0) -> _Pat:
    return _Pat(type_, re.compile(rx, flags), group, priority, method)


PATTERNS: list[_Pat] = [
    _p("SSN", r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])", priority=5),
    _p("SSN", r"\bSSN\b[\s:#-]*(\d{9})(?!\d)", group=1, priority=5, method="label", flags=re.I),
    _p("AADHAAR", r"(?<![\d-])\d{4}[ -]\d{4}[ -]\d{4}(?![\d-])", priority=4),
    _p("AADHAAR", r"\b(?:aadhaar|aadhar|uidai|uid)\b(?:\s*(?:no\.?|number|id))?[\s:#-]*(\d{12})(?!\d)", group=1, priority=5, method="label", flags=re.I),
    _p("ABHA", r"(?<![\d-])\d{2}-\d{4}-\d{4}-\d{4}(?![\d-])", priority=5),
    _p("PAN", r"(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])", priority=4),
    _p("EMAIL", r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+(?![\w-])", priority=5),
    _p("PHONE", r"(?<![\w-])(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?![\w-])", priority=3),
    _p("PHONE", r"(?<![\w-])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?![\w-])", priority=3),
    _p("MRN", r"\b(?:MRN|medical\s+record\s+(?:number|no\.?)|patient\s+id|pid)\b[\s:#-]*([A-Z0-9][A-Z0-9-]{3,24})", group=1, priority=5, method="label", flags=re.I),
    _p("MRN", r"(?<![A-Za-z0-9-])MRN-[A-Z0-9-]{3,}", priority=4),
    _p("INSURANCE_ID", r"\b(?:subscriber\s*id|member\s*id|policy\s*(?:number|no\.?|id)|beneficiary\s*id|insurance\s*id)\b[\s:#-]*([A-Z0-9][A-Z0-9-]{4,24})", group=1, priority=5, method="label", flags=re.I),
    _p("DOB", rf"\b(?:DOB|D\.O\.B\.?|date\s+of\s+birth|birth\s*date|born(?:\s+on)?)\b[\s:\-]*({_DATE})", group=1, priority=6, method="label", flags=re.I),
    _p("DATE", rf"\b(?:admit(?:ted)?(?:\s+on)?|admission(?:\s+date)?|discharge(?:d)?(?:\s+on)?|discharge\s+date|date\s+of\s+death|DOD|died(?:\s+on)?)\b[\s:\-]*({_DATE})", group=1, priority=5, method="label", flags=re.I),
    _p("ADDRESS", r"(?<![\w])\d{1,5}\s+(?:[A-Z][A-Za-z.'’-]*\s+){1,3}" + _STREET + r"\b\.?(?:,\s*[A-Z][A-Za-z .'’-]+){0,3}(?:,?\s*[A-Z]{2}\b)?(?:,?\s*\d{5,6}(?:-\d{4})?)?", priority=3),
    _p("ADDRESS", r"\b(?:home\s+|mailing\s+|residential\s+)?address\s*:\s*([^\n;]{4,160})", group=1, priority=4, method="label", flags=re.I),
    _p("POSTAL_CODE", r"\b(?:pin\s*code|pincode|zip(?:\s*code)?|postal\s+code)\b\s*[:#]?\s*(\d{5,6}(?:-\d{4})?)", group=1, priority=4, method="label", flags=re.I),
    # labelled names: "patient: Jane Doe" (1-3 tokens after a colon) or "patient Jane Q. Doe" (>=2 tokens)
    _p("NAME", rf"{_NAME_LABEL}\s*[:\-]\s*({_NAME_TOK}(?:\s+[A-Z]\.)?(?:\s+{_NAME_TOK}){{0,2}})", group=1, priority=2, method="label"),
    _p("NAME", rf"{_NAME_LABEL}\s+({_NAME_TOK}(?:\s+[A-Z]\.)?\s+{_NAME_TOK}(?:\s+{_NAME_TOK})?)", group=1, priority=2, method="label"),
]


@dataclass
class Finding:
    type: str
    start: int
    end: int
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "start": self.start, "end": self.end, "length": self.end - self.start, "method": self.method}


@dataclass
class ScrubResult:
    redacted_text: str
    findings: list[Finding] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for f in self.findings:
            c[f.type] = c.get(f.type, 0) + 1
        return dict(sorted(c.items()))

    def to_dict(self) -> dict[str, Any]:
        return {"redacted_text": self.redacted_text, "phi_detected": bool(self.findings), "counts": self.counts,
                "findings": [f.to_dict() for f in self.findings]}


def names_from_fhir(resource: dict[str, Any]) -> list[str]:
    """Patient names (and Patient entries inside a Bundle) from FHIR JSON, as full + 'Family, Given' variants."""
    out: list[str] = []
    res = [resource] if resource.get("resourceType") != "Bundle" else [e.get("resource", {}) for e in resource.get("entry", [])]
    for r in res:
        if r.get("resourceType") != "Patient":
            continue
        for n in r.get("name", []):
            given, fam = [g for g in n.get("given", []) if g], n.get("family", "")
            if n.get("text"):
                out.append(n["text"])
            if given and fam:
                out += [" ".join([*given, fam]), f"{fam}, {' '.join(given)}"]
            out += [x for x in [fam, *given] if x]
    return list(dict.fromkeys(out))


def _name_variants(names: Iterable[str]) -> list[str]:
    out: set[str] = set()
    for n in names:
        n = " ".join(n.split())
        if len(n) < 3:
            continue
        out.add(n)
        for tok in re.split(r"[\s,]+", n):
            if len(tok) >= 4 and tok.lower() not in _NAME_STOP:
                out.add(tok)
    return sorted(out, key=len, reverse=True)


def _is_clinical_term(text: str, resolver) -> bool:
    return bool(resolver.find_entities(text)) if resolver else False


def scrub_phi(text: str, known_names: Iterable[str] = (), policy: RedactionPolicy = DEFAULT_POLICY, resolver=None) -> ScrubResult:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"text exceeds {MAX_TEXT_CHARS} characters")
    spans: list[tuple[int, int, str, int, str]] = []  # start, end, type, priority, method

    for p in PATTERNS:
        if p.type not in policy.types:
            continue
        for m in p.rx.finditer(text):
            s, e = (m.start(p.group), m.end(p.group)) if p.group else (m.start(), m.end())
            if s == e:
                continue
            if p.type == "NAME":
                cand = text[s:e]
                toks = re.findall(r"[A-Za-z'’-]+", cand)
                if any(t.lower() in _NAME_STOP for t in toks) or _is_clinical_term(cand, resolver):
                    continue
            spans.append((s, e, p.type, p.priority, p.method))

    if policy.redact_all_dates and "DATE" in policy.types:
        spans += [(m.start(), m.end(), "DATE", 1, "regex") for m in re.finditer(_DATE, text, re.I)]

    if "NAME" in policy.types:
        variants = _name_variants(known_names)
        if variants:
            rx = re.compile(r"(?<![\w])(?:" + "|".join(re.escape(v).replace(r"\ ", r"\s+") for v in variants) + r")(?![\w])", re.I)
            spans += [(m.start(), m.end(), "NAME", 3, "context") for m in rx.finditer(text)
                      if not _is_clinical_term(m.group(0), resolver)]

    # longest span wins, then priority; drop anything overlapping an accepted span
    spans.sort(key=lambda t: (-(t[1] - t[0]), -t[3], t[0]))
    taken: list[tuple[int, int, str, str]] = []
    for s, e, ty, _, me in spans:
        if all(e <= ts or s >= te for ts, te, _, _ in taken):
            taken.append((s, e, ty, me))
    taken.sort()
    out, last = [], 0
    for s, e, ty, _ in taken:
        out += [text[last:s], TOKEN.format(type=ty)]
        last = e
    out.append(text[last:])
    return ScrubResult("".join(out), [Finding(ty, s, e, me) for s, e, ty, me in taken])


@agent_tool
def phi_redaction_scrubber(text: str, known_names: list[str] | None = None) -> dict[str, Any]:
    """Redact PHI/PII from text before it is shown to a model, logged, or returned to a user.

    Detects names (from known_names / the FHIR Patient context / labelled mentions), MRNs, SSNs, phone numbers, emails, DOB and
    other labelled dates, street addresses and postal codes, insurance ids, and Aadhaar / PAN / ABHA identifiers.
    Returns the redacted text with [REDACTED:TYPE] tokens plus findings (type and offsets only, never the values)."""
    ctx = current_context(required=False)
    names = list(known_names or []) + (list(ctx.patient_names) if ctx else [])
    return scrub_phi(text, names, resolver=ctx.resolver if ctx else None).to_dict()
