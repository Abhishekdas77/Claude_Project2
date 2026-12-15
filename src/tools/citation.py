"""citation_verifier: is each claim entailed by the cited triples / chunks?

Pipeline per claim:  parse inline [Source: Doc_ID | Node/Edge_ID] handles -> validate them against the retrieved context
-> gather the cited evidence (whole context if uncited) -> entailment:
    * LLM-as-judge at temperature 0 when a judge is configured (falls back on any judge failure), else
    * deterministic: structured triple match/conflict + lexical coverage over canonicalised tokens (brand == generic)
      with hard guards for numbers, negation and relation/direction conflicts.
Deterministic contradictions (relation conflict, number not in evidence) veto a judge's "entailed".
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from langchain_core.tools import ToolException

from src.config import Settings
from src.pipelines.ingest.entity_resolver import EntityResolver, get_default_resolver
from src.pipelines.ingest.triple_extractor import RuleBasedExtractor
from src.tools.context import Judge, agent_tool, current_context

log = logging.getLogger(__name__)
JUDGE_TEMPERATURE = 0.0
SUPPORT_THRESHOLD = 0.75
HANDLE_RE = re.compile(r"\[Source:\s*([^|\]]+?)\s*\|\s*([^\]]+?)\s*\]")
SENT_RE = re.compile(r"(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z])|\n+")
MAX_CLAIM_CHARS = 8000
MAX_JUDGE_EVIDENCE = 12

REL_PHRASE = {
    "INTERACTS_WITH": "interacts with", "INHIBITS_ENZYME": "inhibits", "INDUCES_ENZYME": "induces",
    "METABOLIZED_BY": "is metabolized by", "REQUIRES_DOSE_ADJUSTMENT": "requires dose adjustment in",
    "REQUIRES_PRIOR_AUTH": "requires prior authorization", "CONTRAINDICATED_IN": "is contraindicated in",
    "TREATS": "is indicated for", "GOVERNED_BY": "is governed by", "HAS_ADVERSE_EFFECT": "may cause",
}
SYMMETRIC = {"INTERACTS_WITH"}
STOP = set("a an the of in on for to and or is are was were be been being by with as at it its this that these those from which who whom "
           "than then also may can should must will would shall has have had do does did per via into onto over under within".split())
NEG = {"not", "no", "never", "without", "cannot", "neither", "nor", "none", "n't", "non"}
NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


class JudgeVerdict(BaseModel):
    entailed: bool = Field(description="True only if the evidence fully supports the claim")
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class LangChainJudge:
    """LLM-as-judge via LangChain structured output, pinned to temperature 0 (live mode; not exercised offline)."""

    def __init__(self, settings: Settings) -> None:
        azure = bool(settings.azure_openai_endpoint and settings.azure_openai_api_key)
        if not azure and settings.openai_api_key is None:
            raise RuntimeError("LLM_MODE=live requires OPENAI_API_KEY or Azure OpenAI settings")
        if azure:
            from langchain_openai import AzureChatOpenAI

            model = AzureChatOpenAI(azure_endpoint=settings.azure_openai_endpoint, api_key=settings.azure_openai_api_key,
                                    api_version=settings.azure_openai_api_version, azure_deployment=settings.llm_model,
                                    temperature=JUDGE_TEMPERATURE)
        else:
            from langchain_openai import ChatOpenAI

            model = ChatOpenAI(model=settings.llm_model, api_key=settings.openai_api_key, base_url=settings.openai_base_url,
                               temperature=JUDGE_TEMPERATURE)
        self.model = model
        self.name = f"judge:{settings.llm_model}"
        self._chain = model.with_structured_output(JudgeVerdict)

    def judge(self, claim: str, evidence: list[str]) -> JudgeVerdict:
        ev = "\n".join(f"- {e}" for e in evidence)
        prompt = ("You are a strict clinical fact-checker. Decide whether the CLAIM is fully entailed by the EVIDENCE alone. "
                  "Numbers, negation, direction of relations and named entities must all match. Brand and generic drug names "
                  "are equivalent. If anything in the claim is not stated in the evidence, answer entailed=false.\n\n"
                  f"CLAIM: {claim}\n\nEVIDENCE:\n{ev}")
        return self._chain.invoke(prompt)


def make_judge(settings: Settings) -> Judge | None:
    return LangChainJudge(settings) if settings.llm_mode == "live" else None


# ------------------------------------------------------------------ evidence model
@dataclass
class Unit:
    kind: str                       # "triple" | "sentence"
    text: str
    doc_ids: set[str]
    ref_ids: set[str]               # ids a [Source: doc | id] handle may use to point at this unit
    facts: set[tuple[str, str, str]] = field(default_factory=set)   # (head, relation, tail) stated by this unit
    chunk_ids: set[str] = field(default_factory=set)                 # triples: chunks that evidence them


@dataclass
class Evidence:
    units: list[Unit] = field(default_factory=list)
    handles: set[tuple[str, str]] = field(default_factory=set)


def _sentences(chunk_text: str) -> list[str]:
    body = "\n".join(l for l in chunk_text.splitlines() if not l.lstrip().startswith("#"))
    return [s.strip() for s in SENT_RE.split(body) if len(s.strip()) > 3]


def build_evidence(ctx_in: Any, resolver: EntityResolver) -> Evidence:
    ev = Evidence()
    if isinstance(ctx_in, str):
        try:
            ctx_in = json.loads(ctx_in)
        except ValueError:  # plain evidence text
            ev.units = [Unit("sentence", s, set(), set()) for s in _sentences(ctx_in)]
            return ev
    if isinstance(ctx_in, list):
        ctx_in = {"triples": ctx_in}
    if not isinstance(ctx_in, dict):
        raise ValueError("subgraph_context must be the retriever output (dict), a JSON string, a list of triples, or text")
    rules = RuleBasedExtractor(resolver)
    for t in ctx_in.get("triples", []):
        h, r, tl = t["head"], t["relation"], t["tail"]
        docs, cids = set(t.get("doc_ids", [])), set(t.get("chunk_ids", []))
        refs = {t.get("edge_id", ""), h, tl} - {""}
        text = f"{t.get('head_name') or h} {REL_PHRASE.get(r, r)} {t.get('tail_name') or tl}"
        ev.units.append(Unit("triple", text, docs, refs, {(h, r, tl)}, cids))
        ev.handles |= {(d, x) for d in docs for x in refs | cids}
    for c in ctx_in.get("chunks", []):
        doc, cid, sec = c.get("doc_id", ""), c.get("chunk_id", ""), c.get("section", "")
        ev.handles |= {(doc, cid)} | ({(doc, sec)} if sec else set())
        for s in _sentences(c.get("text", "")):
            facts = {(x.head.node_id, x.relation.value, x.tail.node_id) for x in rules.hits(s, sec)}
            ev.units.append(Unit("sentence", s, {doc}, {cid} | ({sec} if sec else set()), facts))
    return ev


def select_pool(ev: Evidence, valid: list[tuple[str, str]]) -> list[Unit]:
    """Evidence a claim's citations point at: the cited edge/node triples, the cited chunk's sentences, and the chunks
    that evidence a cited edge (so numbers/negation in the source text are checkable)."""
    ids = {i for _, i in valid}
    pool = [u for u in ev.units if u.ref_ids & ids]
    via_edges = set().union(*(u.chunk_ids for u in pool if u.kind == "triple")) if pool else set()
    pool += [u for u in ev.units if u.kind == "sentence" and u not in pool and u.ref_ids & via_edges]
    return pool


# ------------------------------------------------------------------ text normalisation
def _stem(w: str) -> str:
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w


def normalize(text: str, resolver: EntityResolver) -> tuple[set[str], set[str], set[str], bool]:
    """(content tokens, canonical entity ids, numbers, has_negation). Entity mentions collapse to canonical ids,
    so 'Coumadin' and 'warfarin' are the same token."""
    ments = resolver.find_entities(text)
    ents = {m.node_id for m in ments}
    rest, last = [], 0
    for m in ments:
        rest.append(text[last:m.start])
        last = m.end
    rest.append(text[last:])
    plain = " ".join(rest).lower()
    nums = set(NUM_RE.findall(plain))
    words = re.findall(r"[a-z][a-z'-]*", plain)
    neg = any(w in NEG or w.endswith("n't") for w in words)
    toks = {_stem(w) for w in words if w not in STOP and w not in NEG and len(w) > 2}
    return toks | {f"@{e}" for e in ents}, ents, nums, neg


@dataclass
class ClaimResult:
    claim: str
    supported: bool
    score: float
    method: str
    reason: str
    cited: list[tuple[str, str]]
    invalid_handles: list[tuple[str, str]]
    uncited: bool
    evidence_refs: list[str]

    def to_dict(self) -> dict[str, Any]:
        h = lambda hs: [f"[Source: {d} | {i}]" for d, i in hs]  # noqa: E731
        return {"claim": self.claim, "status": "supported" if self.supported else "unsupported", "score": round(self.score, 3),
                "method": self.method, "reason": self.reason, "cited_handles": h(self.cited),
                "invalid_handles": h(self.invalid_handles), "uncited": self.uncited, "evidence": self.evidence_refs}


def split_claims(text: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Sentence-level claims with their handles ('. [Source: ..]' binds to the previous sentence)."""
    merged: list[str] = []
    for s in (x for x in SENT_RE.split(text.strip()) if x and x.strip()):
        if merged and s.lstrip().startswith("[Source:"):
            merged[-1] += " " + s
        else:
            merged.append(s)
    out = []
    for m in merged:
        plain = HANDLE_RE.sub("", m).strip(" -*\u2022\t")
        if len(plain) >= 3:
            out.append((plain, [(d.strip(), i.strip()) for d, i in HANDLE_RE.findall(m)]))
    return out


def _compare_facts(claim_hits, evidence_facts: set[tuple[str, str, str]]) -> tuple[bool, bool]:
    """(every claim triple present in evidence, some claim triple contradicted by evidence)"""
    if not claim_hits:
        return False, False
    matched, conflict = 0, False
    for h in claim_hits:
        key = (h.head.node_id, h.relation.value, h.tail.node_id)
        sym = h.relation.value in SYMMETRIC
        if key in evidence_facts or (sym and (key[2], key[1], key[0]) in evidence_facts):
            matched += 1
            continue
        for eh, er, et in evidence_facts:
            if {eh, et} != {key[0], key[2]}:
                continue
            if er != key[1]:
                conflict = True                                   # same entities, different relation
            elif (eh, et) == (key[2], key[0]) and not sym:
                conflict = True                                   # same relation, reversed direction
    return matched == len(claim_hits), conflict


def verify_claim(claim: str, handles: list[tuple[str, str]], ev: Evidence, resolver: EntityResolver,
                 judge: Judge | None = None, threshold: float = SUPPORT_THRESHOLD) -> ClaimResult:
    invalid = [h for h in handles if h not in ev.handles]
    valid = [h for h in handles if h in ev.handles]
    uncited = not handles
    if invalid:  # a fabricated / out-of-context citation is never acceptable in an audit-ready answer
        return ClaimResult(claim, False, 0.0, "citation", "cited handle(s) not found in the retrieved context", valid, invalid, False, [])
    pool = ev.units if uncited else select_pool(ev, valid)

    c_toks, c_ents, c_nums, c_neg = normalize(claim, resolver)
    norm = [(u, *normalize(u.text, resolver)) for u in pool]            # (unit, toks, ents, nums, neg)
    ev_toks = set().union(*(n[1] for n in norm)) if norm else set()
    ev_ents = set().union(*(n[2] for n in norm)) if norm else set()
    ev_ents |= {x for u in pool for f in u.facts for x in (f[0], f[2])}
    ev_nums = set().union(*(n[3] for n in norm)) if norm else set()
    facts = set().union(*(u.facts for u in pool)) if pool else set()
    coverage = len(c_toks & ev_toks) / len(c_toks) if c_toks else 0.0
    ranked = sorted(norm, key=lambda n: (-len(c_toks & n[1]), n[0].text))
    refs = [sorted(n[0].ref_ids)[0] for n in ranked[:3] if n[0].ref_ids]

    all_matched, conflict = _compare_facts(RuleBasedExtractor(resolver).hits(claim), facts)
    veto: str | None = None
    if not pool:
        veto = "cited handles match no evidence" if handles else "no evidence in context"
    elif conflict:
        veto = "relation_mismatch: the evidence states a different relation or direction between these entities"
    elif c_nums - ev_nums:
        veto = f"number_mismatch: {sorted(c_nums - ev_nums)} not in evidence"
    elif c_ents - ev_ents:
        veto = f"entity_not_in_evidence: {sorted(c_ents - ev_ents)}"
    elif ranked and c_neg != ranked[0][4]:
        veto = "negation_mismatch: claim and best-matching evidence differ in negation"

    method, score, supported, reason = "lexical", coverage, False, ""
    if judge is not None and not veto:
        try:
            v = judge.judge(claim, [n[0].text for n in ranked[:MAX_JUDGE_EVIDENCE]])
            supported, method = bool(v.entailed), "judge"
            score = float(v.confidence) if v.entailed else round(1.0 - float(v.confidence), 3)
            reason = v.rationale or ("entailed" if supported else "not entailed")
        except Exception as exc:  # LLM down / 429 / malformed output -> deterministic fallback
            log.warning("judge failed (%s); falling back to lexical check", exc)
            method = "lexical_fallback"
    if method not in ("judge",):
        score = 1.0 if (all_matched and not veto) else coverage
        supported = veto is None and score >= threshold
        reason = veto or ("structured triple match" if all_matched else f"lexical coverage {coverage:.2f}" + ("" if supported else f" < {threshold}"))
    if veto:
        supported, score, reason = False, 0.0, veto
        method = "veto" if method == "judge" else method
    return ClaimResult(claim, supported, score, method, reason, valid, invalid, uncited, refs)


def verify(claim_text: str, context: Any, resolver: EntityResolver | None = None, judge: Judge | None = None,
           require_citations: bool = False, threshold: float = SUPPORT_THRESHOLD) -> dict[str, Any]:
    if not isinstance(claim_text, str) or not claim_text.strip():
        raise ValueError("claim must be a non-empty string")
    if len(claim_text) > MAX_CLAIM_CHARS:
        raise ValueError(f"claim exceeds {MAX_CLAIM_CHARS} characters")
    resolver = resolver or get_default_resolver()
    ev = build_evidence(context, resolver)
    claims = split_claims(claim_text)
    if not claims:
        raise ValueError("no verifiable claim found in text")
    results = [verify_claim(c, h, ev, resolver, judge, threshold) for c, h in claims]
    if require_citations:
        for r in results:
            if r.uncited and r.supported:
                r.supported, r.reason = False, "uncited: a [Source: Doc_ID | Node/Edge_ID] citation is required"
    n_sup = sum(r.supported for r in results)
    methods = {r.method for r in results}
    return {
        "verdict": "supported" if n_sup == len(results) else "unsupported" if n_sup == 0 else "partially_supported",
        "score": round(n_sup / len(results), 3),                     # share of supported claims (faithfulness)
        "mean_claim_score": round(sum(r.score for r in results) / len(results), 3),
        "supported_count": n_sup, "unsupported_count": len(results) - n_sup,
        "citation_coverage": round(sum(not r.uncited for r in results) / len(results), 3),
        "invalid_handles": sorted({f"[Source: {d} | {i}]" for r in results for d, i in r.invalid_handles}),
        "method": methods.pop() if len(methods) == 1 else "mixed", "claims": [r.to_dict() for r in results],
    }


@agent_tool
def citation_verifier(claim: str, subgraph_context: dict[str, Any] | list[Any] | str, require_citations: bool = False) -> dict[str, Any]:
    """Check that each claim in `claim` is entailed by the retrieved evidence (`subgraph_context` = output of
    multi_hop_subgraph_retriever). Claims may carry inline '[Source: Doc_ID | Node/Edge_ID]' citations, which are validated
    against the context. Returns per-claim supported/unsupported with a score, the overall faithfulness score
    (share of supported claims) and citation coverage. Uses an LLM judge at temperature 0 when configured, otherwise a
    deterministic structured + lexical check."""
    ctx = current_context(required=False)
    try:
        return verify(claim, subgraph_context, ctx.resolver if ctx else None, ctx.judge if ctx else None, require_citations)
    except ValueError as e:
        raise ToolException(str(e)) from e
