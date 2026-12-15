"""Per-request tool context. The tenant is injected by the platform (API / graph node), never by the LLM:
tool schemas deliberately have no tenant_id argument."""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol

from langchain_core.tools import ToolException

from src.config import Settings, get_settings
from src.pipelines.index.hybrid_retriever import HybridRetriever
from src.pipelines.ingest.entity_resolver import EntityResolver, get_default_resolver


class Judge(Protocol):
    """LLM-as-judge entailment interface (see citation.py)."""
    name: str

    def judge(self, claim: str, evidence: list[str]) -> Any: ...


@dataclass
class ToolContext:
    tenant_id: str
    retriever: HybridRetriever | None = None
    resolver: EntityResolver = field(default_factory=get_default_resolver)
    settings: Settings = field(default_factory=get_settings)
    patient_names: list[str] = field(default_factory=list)   # from FHIR Patient context, for name redaction
    judge: Judge | None = None                                 # None -> lexical fallback
    max_hops_cap: int | None = None                            # SRE circuit breaker: clamps requested max_hops
    top_k_edges: int | None = None                             # None -> settings.top_k_edges (15)
    max_chunks: int | None = None                              # None -> retriever default (4); platform-set, not an LLM argument


_CTX: contextvars.ContextVar[ToolContext | None] = contextvars.ContextVar("tool_context", default=None)


@contextmanager
def tool_context(ctx: ToolContext) -> Iterator[ToolContext]:
    token = _CTX.set(ctx)
    try:
        yield ctx
    finally:
        _CTX.reset(token)


def set_tool_context(ctx: ToolContext | None) -> None:
    _CTX.set(ctx)


def current_context(required: bool = True) -> ToolContext | None:
    ctx = _CTX.get()
    if ctx is None and required:
        raise ToolException("no tool context configured: the platform must set the tenant before tools run")
    return ctx


def agent_tool(fn):
    """@tool that returns ToolException messages to the agent instead of raising (so it can self-correct)."""
    from langchain_core.tools import tool

    t = tool(fn)
    t.handle_tool_error = True
    return t
