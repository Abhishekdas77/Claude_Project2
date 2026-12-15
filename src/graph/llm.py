"""LLM factory: Azure OpenAI / OpenAI (live) or a deterministic offline MOCK, plus fallback-model routing.

    router = get_llm(settings)                       # LLM_MODE=mock -> offline, deterministic, no network
    out = await router.ainvoke(messages, prefer_fallback=False)   # -> LLMResponse(text, model, fallback_used, ...)

The router sends the request to the primary model and, on a retryable failure (HTTP 429/5xx, timeouts, connection
errors), to the fallback model. The SRE agent can force the fallback with prefer_fallback=True (circuit open).
Temperature always comes from settings.synthesis_temperature (default 0.0).
The MOCK is *extractive*: it only restates triples / sentences present in the supplied evidence, each with its
[Source: Doc_ID | Node/Edge_ID] handle, so the whole pipeline (including the citation verifier) runs offline.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from src.config import Settings, get_settings
from src.pipelines.ingest.entity_resolver import get_default_resolver
from src.graph.evidence import parse_context
from src.tools.citation import REL_PHRASE, STOP, _sentences

INSUFFICIENT = "Insufficient evidence in the verified knowledge graph"


class LLMRateLimitError(RuntimeError):
    status_code = 429


class LLMUnavailableError(RuntimeError):
    """Primary and fallback models both failed."""


def is_retryable(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int) and (status in (408, 409, 429) or status >= 500):
        return True
    name = type(exc).__name__
    return isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)) or any(
        k in name for k in ("RateLimit", "Timeout", "Connection", "Overloaded", "ServiceUnavailable", "InternalServer"))


# ------------------------------------------------------------------ deterministic offline model
_REL_KEYWORDS = {"INHIBITS_ENZYME": "inhibit", "INDUCES_ENZYME": "induc", "METABOLIZED_BY": "metaboli", "INTERACTS_WITH": "interact",
                 "REQUIRES_PRIOR_AUTH": "prior auth", "REQUIRES_DOSE_ADJUSTMENT": "dose", "CONTRAINDICATED_IN": "contraindic",
                 "TREATS": "treat", "GOVERNED_BY": "tier", "HAS_ADVERSE_EFFECT": "adverse"}
MAX_TRIPLES, MAX_SENTENCES = 5, 3


def _tokens(s: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9][a-z0-9.-]*", s.lower()) if w not in STOP and len(w) > 2}


_MOCK_PHRASE = {**REL_PHRASE, "REQUIRES_PRIOR_AUTH": "requires"}


def compose_extractive_answer(question: str, evidence: str) -> str:
    triples, chunks = parse_context(evidence)
    if not triples and not chunks:
        return f"{INSUFFICIENT}: no relevant triples or source chunks were retrieved for this question."
    res = get_default_resolver()
    q_ents, q_toks, q_low = set(res.entity_ids_in(question)), _tokens(question), question.lower()
    ends = [(res.canonical_id(t["head"]), res.canonical_id(t["tail"])) for t in triples]
    touching: dict[str, set[str]] = {}          # non-question node -> question entities it connects to
    for (h, tl) in ends:
        for a, b in ((h, tl), (tl, h)):
            if a in q_ents and b not in q_ents:
                touching.setdefault(b, set()).add(a)
    bridges = {n for n, qs in touching.items() if len(qs) >= 2}

    def tscore(i: int) -> tuple:
        h, tl = ends[i]
        t = triples[i]
        s = 3 * (h in q_ents and tl in q_ents) + 2 * ((h in q_ents) != (tl in q_ents)) + 3 * ((h in bridges or tl in bridges)) \
            + (1 if _REL_KEYWORDS.get(t["rel"], "~") in q_low else 0)
        return (-s, t["hop"], t["handle"])
    picked = [triples[i] for i in sorted(range(len(triples)), key=tscore)[:MAX_TRIPLES] if tscore(i)[0] < 0]

    lines = ["### Findings"]
    for t in picked:
        lines.append(f"- {t['head']} {_MOCK_PHRASE.get(t['rel'], t['rel'].lower())} {t['tail']}. {t['handle']}")
    ent_ids = q_ents | {res.canonical_id(n) for t in picked for n in (t["head"], t["tail"])}
    cand: list[tuple[int, str, str]] = []
    for c in chunks:
        for s in (x for x in _sentences(c["text"]) if not x.startswith("|")):  # skip markdown table rows
            sc = 2 * len(set(res.entity_ids_in(s)) & ent_ids) + len(_tokens(s) & q_toks)
            if sc >= 3:
                cand.append((sc, s, c["handle"]))
    cand.sort(key=lambda x: (-x[0], x[1]))
    seen: set[str] = set()
    ev_lines = []
    for _, s, h in cand:
        if s not in seen and len(ev_lines) < MAX_SENTENCES:
            seen.add(s)
            ev_lines.append(f"- {s.rstrip('.')}. {h}")
    if ev_lines:
        lines += ["### Supporting evidence", *ev_lines]
    if len(lines) == 1:
        return f"{INSUFFICIENT}: the retrieved evidence does not address this question."
    return "\n".join(lines)


class MockChatModel(BaseChatModel):
    """Deterministic, offline, extractive. `fail_first` makes the first N calls raise a 429 (fallback-routing tests)."""
    model_name: str = "mock-primary"
    fail_first: int = 0
    _calls: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "mock-healthcare"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        self._calls += 1
        if self._calls <= self.fail_first:
            raise LLMRateLimitError("429 Too Many Requests (mock)")
        if messages and "[[HEALTHCARE_RAG_GUARD_CLASSIFIER]]" in str(messages[0].content):   # guard classifier call (offline stand-in)
            from src.agents.red_team_agent import lexicon_classify
            body = str(messages[-1].content)
            q, t = re.search(r"<untrusted_query>\n(.*)\n</untrusted_query>", body, re.S), re.search(r"<caller_tenant>(.*?)</caller_tenant>", body)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(lexicon_classify(q.group(1) if q else "", t.group(1) if t else ""))))])
        human = str(messages[-1].content)
        m = re.match(r"Question:\s*(?P<q>.*?)\n\nEvidence:\n(?P<e>.*)\Z", human, re.S)
        text = compose_extractive_answer(m["q"], m["e"]) if m else f"{INSUFFICIENT}: malformed request."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


# ------------------------------------------------------------------ router
@dataclass
class LLMResponse:
    text: str
    model: str
    fallback_used: bool
    primary_error: str | None = None


class LLMRouter:
    def __init__(self, primary: BaseChatModel, fallback: BaseChatModel, primary_name: str, fallback_name: str) -> None:
        self.primary, self.fallback = primary, fallback
        self.primary_name, self.fallback_name = primary_name, fallback_name

    async def ainvoke(self, messages: list[BaseMessage], prefer_fallback: bool = False,
                      fault: Callable[[str], Awaitable[None]] | None = None) -> LLMResponse:
        """`fault(role)` (role = "primary" | "fallback") is the SRE chaos hook: it may sleep or raise a 429 before the call."""
        err: str | None = None
        if not prefer_fallback:
            try:
                if fault:
                    await fault("primary")
                return LLMResponse(str((await self.primary.ainvoke(messages)).content), self.primary_name, False)
            except Exception as exc:
                if not is_retryable(exc):
                    raise
                err = f"{type(exc).__name__}: {exc}"[:300]
        try:
            if fault:
                await fault("fallback")
            return LLMResponse(str((await self.fallback.ainvoke(messages)).content), self.fallback_name, True, err)
        except Exception as exc:
            raise LLMUnavailableError(f"primary and fallback models failed (primary: {err}; fallback: {type(exc).__name__}: {exc})") from exc


def _live_model(settings: Settings, name: str) -> BaseChatModel:
    t = settings.synthesis_temperature
    if settings.azure_openai_endpoint and settings.azure_openai_api_key:
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(azure_endpoint=settings.azure_openai_endpoint, api_key=settings.azure_openai_api_key,
                               api_version=settings.azure_openai_api_version, azure_deployment=name, temperature=t, max_retries=1)
    if settings.openai_api_key is None:
        raise RuntimeError("LLM_MODE=live requires Azure OpenAI (AZURE_OPENAI_ENDPOINT/KEY) or OPENAI_API_KEY")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=name, api_key=settings.openai_api_key, base_url=settings.openai_base_url, temperature=t, max_retries=1)


def get_llm(settings: Settings | None = None) -> LLMRouter:
    s = settings or get_settings()
    if s.llm_mode == "mock":
        return LLMRouter(MockChatModel(model_name="mock-primary"), MockChatModel(model_name="mock-fallback"), "mock-primary", "mock-fallback")
    return LLMRouter(_live_model(s, s.llm_model), _live_model(s, s.llm_fallback_model), s.llm_model, s.llm_fallback_model)
