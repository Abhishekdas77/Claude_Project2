"""Triple extraction: LLM (structured output) with offline MOCK mode, a deterministic
rule-based fallback, and a FHIR-structured extractor. Heads/tails are canonicalised
through the EntityResolver. Output: {"head","relation","tail","provenance":chunk_id,"weight"}.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.pipelines.ingest.entity_resolver import EntityMention, EntityResolver, get_default_resolver
from src.pipelines.ingest.models import Chunk, EdgeType, Triple

log = logging.getLogger(__name__)

# relation -> (allowed head types, allowed tail types); types come from node_id prefix
_D, _C, _E, _P, _R = "DRUG", "CONDITION", "ENZYME", "POLICY", "REGULATION"
EDGE_SCHEMA: dict[EdgeType, tuple[set[str], set[str]]] = {
    EdgeType.INTERACTS_WITH: ({_D}, {_D}),
    EdgeType.INHIBITS_ENZYME: ({_D}, {_E}),
    EdgeType.INDUCES_ENZYME: ({_D}, {_E}),
    EdgeType.METABOLIZED_BY: ({_D}, {_E}),
    EdgeType.REQUIRES_DOSE_ADJUSTMENT: ({_D}, {_C, _D}),
    EdgeType.REQUIRES_PRIOR_AUTH: ({_D}, {_P}),
    EdgeType.CONTRAINDICATED_IN: ({_D}, {_C, _D}),
    EdgeType.TREATS: ({_D}, {_C}),
    EdgeType.GOVERNED_BY: ({_D, _C, _P}, {_R, _P}),
    EdgeType.HAS_ADVERSE_EFFECT: ({_D}, {_C}),
}


def node_type(node_id: str) -> str:
    return node_id.split(":", 1)[0]


def valid_edge(head: str, rel: EdgeType, tail: str) -> bool:
    """Type-check resolved endpoints; unresolved endpoints are not type-checked."""
    if head == tail:
        return False
    hts, tts = EDGE_SCHEMA[rel]
    if not head.startswith("UNRESOLVED:") and node_type(head) not in hts:
        return False
    if not tail.startswith("UNRESOLVED:") and node_type(tail) not in tts:
        return False
    return True


# ---------------------------------------------------------------- raw LLM schema
class RawTriple(BaseModel):
    head: str = Field(description="Head entity surface form exactly as written in the text")
    relation: EdgeType
    tail: str = Field(description="Tail entity surface form exactly as written in the text")
    weight: float = Field(0.5, ge=0.0, le=1.0, description="Confidence/strength of the stated relation")


class RawExtraction(BaseModel):
    triples: list[RawTriple] = Field(default_factory=list)


class LLMClient(Protocol):
    name: str

    def extract(self, text: str, section_header: str) -> RawExtraction: ...


SYSTEM_PROMPT = (
    "You extract knowledge-graph triples from synthetic clinical/regulatory text. "
    "Only extract relations explicitly stated. Use exactly these relation types: "
    + ", ".join(e.value for e in EdgeType)
    + ". Use entity names as written (brand names are fine). Weight in [0,1] reflects how "
    "strongly/explicitly the text asserts the relation. Never output patient identifiers."
)


class LangChainLLM:
    """Live structured-output extraction via LangChain (OpenAI or Azure OpenAI)."""

    def __init__(self, settings: Settings) -> None:
        azure = bool(settings.azure_openai_endpoint and settings.azure_openai_api_key)
        if not azure and settings.openai_api_key is None:
            raise RuntimeError("LLM_MODE=live requires OPENAI_API_KEY or Azure OpenAI settings")
        from langchain_core.prompts import ChatPromptTemplate

        if azure:
            from langchain_openai import AzureChatOpenAI

            model = AzureChatOpenAI(
                azure_endpoint=settings.azure_openai_endpoint,
                api_key=settings.azure_openai_api_key,
                api_version=settings.azure_openai_api_version,
                azure_deployment=settings.llm_model,
                temperature=settings.extraction_temperature,
            )
        else:
            from langchain_openai import ChatOpenAI

            model = ChatOpenAI(
                model=settings.llm_model,
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                temperature=settings.extraction_temperature,
            )
        self.name = f"live:{settings.llm_model}"
        prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", "Section: {header}\n\nText:\n{text}")]
        )
        self._chain = prompt | model.with_structured_output(RawExtraction)

    def extract(self, text: str, section_header: str) -> RawExtraction:
        return self._chain.invoke({"header": section_header, "text": text})


# ---------------------------------------------------------------- rule-based core
@dataclass
class _Hit:
    head: EntityMention
    relation: EdgeType
    tail: EntityMention
    weight: float
    evidence: str


_CUES: list[tuple[EdgeType, re.Pattern[str], float]] = [
    (EdgeType.CONTRAINDICATED_IN, re.compile(r"contraindicated\s+(?:in|for|with)|contraindications?\s*(?:in|for|include|:)|should\s+not\s+be\s+used\s+in|avoid(?:ed)?\s+in", re.I), 0.9),
    (EdgeType.INTERACTS_WITH, re.compile(r"interacts?\s+with|interactions?\s+(?:with|between)|concomitant(?:ly)?|co-?administ\w+", re.I), 0.75),
    (EdgeType.INHIBITS_ENZYME, re.compile(r"inhibits?|inhibitor\s+of|inhibition\s+of", re.I), 0.8),
    (EdgeType.INDUCES_ENZYME, re.compile(r"induces?|inducer\s+of", re.I), 0.8),
    (EdgeType.METABOLIZED_BY, re.compile(r"metaboli[sz]ed\s+by|substrate\s+of", re.I), 0.8),
    (EdgeType.REQUIRES_DOSE_ADJUSTMENT, re.compile(r"dose\s+adjustment|adjust(?:ing)?\s+the\s+dose|reduc(?:e|ed|tion)\s+(?:of\s+)?(?:the\s+)?dose|lower(?:ed)?\s+(?:the\s+)?dose", re.I), 0.75),
    (EdgeType.TREATS, re.compile(r"indicated\s+for|used\s+to\s+treat|treats?|treatment\s+of|prescribed\s+for", re.I), 0.8),
    (EdgeType.HAS_ADVERSE_EFFECT, re.compile(r"(?:may|can)\s+cause|associated\s+with\s+(?:an\s+increased\s+)?risk\s+of", re.I), 0.65),
    (EdgeType.GOVERNED_BY, re.compile(r"governed\s+by|in\s+accordance\s+with|regulated\s+by|required\s+by", re.I), 0.8),
]
_CUE_FIRST = {EdgeType.INTERACTS_WITH, EdgeType.REQUIRES_DOSE_ADJUSTMENT}
# relations whose head may be inferred from the last drug in context ("WARNING: contraindicated in X")
_CTX_HEAD_OK = {EdgeType.CONTRAINDICATED_IN, EdgeType.REQUIRES_DOSE_ADJUSTMENT, EdgeType.HAS_ADVERSE_EFFECT}
_PRIOR_AUTH_CUE = re.compile(r"prior[\s-]auth\w*|pre-?authori[sz]ation", re.I)
_SEG_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


class RuleBasedExtractor:
    """Deterministic cue-phrase extractor over resolver mentions."""

    def __init__(self, resolver: EntityResolver) -> None:
        self.r = resolver

    def hits(self, text: str, section_header: str = "") -> list[_Hit]:
        out: list[_Hit] = []
        ctx = [m for m in self.r.find_entities(section_header) if node_type(m.node_id) == _D]
        context_drug: EntityMention | None = ctx[0] if ctx else None
        for seg in (s.strip() for s in _SEG_SPLIT.split(text)):
            if not seg or seg.startswith("#"):
                continue
            ments = self.r.find_entities(seg)
            if not ments:
                continue
            out += self._segment_hits(seg, ments, context_drug)
            drugs = [m for m in ments if node_type(m.node_id) == _D]
            if drugs:
                context_drug = drugs[-1]
        return out

    def _segment_hits(self, seg: str, ments: list[EntityMention], ctx_drug: EntityMention | None) -> list[_Hit]:
        hits: list[_Hit] = []
        drugs = [m for m in ments if node_type(m.node_id) == _D]
        # prior authorization: cue is itself a Policy entity
        if _PRIOR_AUTH_CUE.search(seg):
            pol = [m for m in ments if m.node_id == "POLICY:prior_authorization"]
            head = drugs[0] if drugs else ctx_drug
            if pol and head:
                hits.append(_Hit(head, EdgeType.REQUIRES_PRIOR_AUTH, pol[0], 0.8, seg[:200]))
        for rel, pat, w in _CUES:
            for cm in pat.finditer(seg):
                hts, tts = EDGE_SCHEMA[rel]
                if rel == EdgeType.REQUIRES_DOSE_ADJUSTMENT:
                    tts = {_C}  # rules: the adjusting factor is a condition, not another drug
                before = [m for m in ments if m.end <= cm.start() and node_type(m.node_id) in hts]
                after = [m for m in ments if m.start >= cm.end()]
                head, weight = (before[-1] if before else None), w
                if head is None:
                    cand = [m for m in after if node_type(m.node_id) in hts]
                    if rel in _CUE_FIRST and cand:  # "concomitant use of A and B", "dose adjustment of X ..."
                        head, after = cand[0], [m for m in after if m is not cand[0]]
                    elif ctx_drug and rel in _CTX_HEAD_OK:  # "WARNING: contraindicated in X" -> last drug in context
                        head, weight = ctx_drug, w - 0.15
                if head is None:
                    continue
                for t in after:
                    if node_type(t.node_id) in tts and t.node_id != head.node_id:
                        hits.append(_Hit(head, rel, t, round(weight, 2), seg[:200]))
        return hits

    def extract(self, chunk: Chunk) -> list[Triple]:
        return [
            Triple(
                head=h.head.node_id, relation=h.relation, tail=h.tail.node_id,
                provenance=chunk.chunk_id, weight=h.weight, method="rule", evidence=h.evidence,
            )
            for h in self.hits(chunk.text, chunk.section_header)
        ]


class MockLLM:
    """Offline stand-in for the LLM: same schema, surface-form output, no network."""

    name = "mock"

    def __init__(self, resolver: EntityResolver) -> None:
        self._rules = RuleBasedExtractor(resolver)

    def extract(self, text: str, section_header: str) -> RawExtraction:
        return RawExtraction(
            triples=[
                RawTriple(head=h.head.surface, relation=h.relation, tail=h.tail.surface, weight=h.weight)
                for h in self._rules.hits(text, section_header)
            ]
        )


# ---------------------------------------------------------------- FHIR structured
def _concept(x: Any) -> dict[str, Any] | None:
    """Accept CodeableConcept, CodeableReference, or {'itemCodeableConcept': ...}."""
    if not isinstance(x, dict):
        return None
    for k in ("concept", "itemCodeableConcept", "diseaseSymptomProcedure"):
        if isinstance(x.get(k), dict):
            return _concept(x[k])
    if "coding" in x or "text" in x:
        return x
    if "display" in x:  # Reference
        return {"text": x["display"]}
    return None


class FHIRExtractor:
    """Deterministic extraction from FHIR resources (MedicationRequest, ClinicalUseDefinition)."""

    def __init__(self, resolver: EntityResolver) -> None:
        self.r = resolver

    def _node(self, cc: dict[str, Any] | None) -> str | None:
        if not cc:
            return None
        for c in cc.get("coding", []):
            nid = self.r.resolve_code(c.get("system", ""), c.get("code", ""))
            if nid:
                return nid
        for c in cc.get("coding", []):
            if c.get("display"):
                return self.r.canonical_id(c["display"])
        return self.r.canonical_id(cc["text"]) if cc.get("text") else None

    def extract(self, res: dict[str, Any], chunk_id: str) -> list[Triple]:
        rt = res.get("resourceType")
        pairs: list[tuple[str | None, EdgeType, str | None]] = []
        if rt == "MedicationRequest":
            med = self._node(_concept(res.get("medicationCodeableConcept")))
            pairs += [(med, EdgeType.TREATS, self._node(_concept(r))) for r in res.get("reasonCode", [])]
        elif rt == "ClinicalUseDefinition":
            kind = res.get("type")
            subjects = [self._node(_concept(s)) for s in res.get("subject", [])]
            if kind == "contraindication":
                dz = self._node(_concept((res.get("contraindication") or {}).get("diseaseSymptomProcedure")))
                pairs += [(s, EdgeType.CONTRAINDICATED_IN, dz) for s in subjects]
            elif kind == "interaction":
                items = [
                    self._node(_concept(it.get("item") or it))
                    for it in (res.get("interaction") or {}).get("interactant", [])
                ]
                members = [n for n in subjects + items if n]
                pairs += [(members[0], EdgeType.INTERACTS_WITH, t) for t in members[1:]] if members else []
        out: list[Triple] = []
        for h, rel, t in pairs:
            if h and t and valid_edge(h, rel, t):
                out.append(Triple(
                    head=h, relation=rel, tail=t, provenance=chunk_id, weight=0.95, method="fhir",
                    resolved=not (h.startswith("UNRESOLVED:") or t.startswith("UNRESOLVED:")),
                    evidence=f"{rt}/{res.get('id', '')}",
                ))
        return out


# ---------------------------------------------------------------- orchestrator
def make_llm_client(settings: Settings, resolver: EntityResolver) -> LLMClient:
    if settings.llm_mode == "live":
        return LangChainLLM(settings)
    return MockLLM(resolver)


class TripleExtractor:
    def __init__(
        self,
        resolver: EntityResolver | None = None,
        llm: LLMClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.resolver = resolver or get_default_resolver()
        self.llm = llm or make_llm_client(self.settings, self.resolver)
        self.rules = RuleBasedExtractor(self.resolver)
        self.fhir = FHIRExtractor(self.resolver)

    def extract_chunk(self, chunk: Chunk) -> list[Triple]:
        resource = chunk.metadata.get("fhir_resource")
        if resource:  # structured source -> deterministic, no LLM
            triples = self.fhir.extract(resource, chunk.chunk_id)
        else:
            try:
                raw = self.llm.extract(chunk.text, chunk.section_header)
                triples = self._resolve(raw, chunk)
            except Exception as exc:  # LLM down / 429 / schema failure -> rule fallback
                log.warning("llm extraction failed (%s); using rule-based fallback", exc,
                            extra={"chunk_id": chunk.chunk_id})
                triples = self.rules.extract(chunk)
        return _dedupe(triples)

    def extract_chunks(self, chunks: list[Chunk]) -> list[Triple]:
        return [t for c in chunks for t in self.extract_chunk(c)]

    def _resolve(self, raw: RawExtraction, chunk: Chunk) -> list[Triple]:
        method = "mock" if self.llm.name == "mock" else "llm"
        out: list[Triple] = []
        for rt in raw.triples:
            h, t = self.resolver.canonical_id(rt.head), self.resolver.canonical_id(rt.tail)
            if not valid_edge(h, rt.relation, t):
                continue
            out.append(Triple(
                head=h, relation=rt.relation, tail=t, provenance=chunk.chunk_id, weight=rt.weight,
                method=method,  # type: ignore[arg-type]
                resolved=not (h.startswith("UNRESOLVED:") or t.startswith("UNRESOLVED:")),
            ))
        return out


def _dedupe(triples: list[Triple]) -> list[Triple]:
    best: dict[tuple[str, str, str, str], Triple] = {}
    for t in triples:
        if t.key() not in best or t.weight > best[t.key()].weight:
            best[t.key()] = t
    return list(best.values())
