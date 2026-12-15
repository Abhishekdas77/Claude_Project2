"""Dependencies injected into the graph nodes (so the graph itself stays pure and testable)."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.config import Settings, get_settings
from src.graph.llm import LLMRouter, get_llm
from src.mcp_servers.client import MCPToolbox
from src.mcp_servers.clinical_terminology import TerminologyService
from src.mcp_servers.telemetry_store import TelemetryRepo
from src.pipelines.index.embedder import Embedder
from src.pipelines.index.hybrid_retriever import HybridRetriever
from src.pipelines.ingest.entity_resolver import EntityResolver, get_default_resolver
from src.optimization.semantic_cache import SemanticCache
from src.optimization.token_ledger import TokenLedger
from src.storage.cache import make_redis
from src.tools.citation import make_judge
from src.tools.context import Judge

log = logging.getLogger(__name__)


# ---- entity linking: mcp-clinical-terminology ------------------------------------------------
class TerminologyClient(Protocol):
    async def resolve(self, term: str) -> dict[str, Any]: ...


class InProcessTerminology:
    """Runs the same TerminologyService the MCP server wraps, without a subprocess (default for local/dev/tests)."""

    def __init__(self, svc: TerminologyService | None = None) -> None:
        self.svc = svc or TerminologyService()

    async def resolve(self, term: str) -> dict[str, Any]:
        return await asyncio.to_thread(self.svc.resolve, term)


class MCPTerminology:
    """Calls the `resolve_canonical_entity` tool of mcp-clinical-terminology through the LangChain MCP client."""

    def __init__(self, toolbox: MCPToolbox) -> None:
        self.box = toolbox

    async def resolve(self, term: str) -> dict[str, Any]:
        import json

        if "resolve_canonical_entity" not in self.box._tools:
            await self.box.get_tools(["clinical_terminology"])
        out = await self.box.tool("resolve_canonical_entity").ainvoke({"term": term})
        if isinstance(out, list):
            out = "".join(b["text"] if isinstance(b, dict) else str(b) for b in out)
        return json.loads(out)


# ---- telemetry sink --------------------------------------------------------------------------
class TelemetrySink(Protocol):
    def emit(self, tenant_id: str, record: dict[str, Any]) -> None: ...


class RepoTelemetrySink:
    """Writes one trace + the KPI metrics to the telemetry store that mcp-telemetry-store serves."""
    METRICS = ("latency_ms", "faithfulness", "token_reduction_pct", "cache_hit", "hops", "retries", "tokens_total",
               "rolling_faithfulness", "rolling_context_recall", "rolling_cache_hit_ratio")

    def __init__(self, repo: TelemetryRepo) -> None:
        self.repo = repo

    def emit(self, tenant_id: str, record: dict[str, Any]) -> None:
        self.repo.write_trace(tenant_id, record)
        for m in self.METRICS:
            v = record.get(m)
            if isinstance(v, (int, float)):  # bool is an int: cache_hit -> 0/1
                self.repo.write_metric(tenant_id, m, float(v), tags={"status": record.get("status", "")})


    def flush(self) -> None:
        """Persist the local Cosmos stand-in to disk so the mcp-telemetry-store subprocess sees the traces (no-op on Cosmos)."""
        self.repo.docs.flush()


class NullTelemetrySink:
    def emit(self, tenant_id: str, record: dict[str, Any]) -> None:
        return None


# ---- SRE hook (the real agent is src/agents/sre_agent.py; Services.build installs it by default) -----------
@dataclass
class SREDirective:
    circuit_state: str = "closed"        # closed | half_open | open
    max_hops_cap: int | None = None      # throttle traversal (load -> 1)
    prefer_fallback_model: bool = False  # route synthesis to the fallback model
    serve_degraded: bool = False         # circuit open / probe quota used: cache or degraded answer, no retrieval, no LLM
    aggressive_cache: bool = False       # lower the semantic-cache threshold and lengthen TTLs
    probe: bool = False                  # this request is a HALF_OPEN trial request
    mode: str = "normal"                 # normal | throttled | probing | open
    reasons: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "reasons": list(self.reasons)}


class SREHook(Protocol):
    def before(self, stage: str, state: dict[str, Any]) -> SREDirective: ...   # stage: "retrieve" | "synthesize"
    def on_error(self, stage: str, state: dict[str, Any], exc: BaseException) -> None: ...
    # optional (the graph uses getattr, so minimal hooks still work): admit(state) -> SREDirective (pre-retrieval check),
    # async observe(state) (post-execution monitor), async retrieval_fault(), async llm_fault(role)


class NoopSRE:
    def before(self, stage: str, state: dict[str, Any]) -> SREDirective:
        return SREDirective()

    def on_error(self, stage: str, state: dict[str, Any], exc: BaseException) -> None:
        log.warning("sre.noop on_error stage=%s %s", stage, type(exc).__name__)   # message may echo user input: type only


@dataclass
class Services:
    settings: Settings
    retriever: HybridRetriever
    llm: LLMRouter
    terminology: TerminologyClient
    cache: SemanticCache | None = None
    telemetry: TelemetrySink = field(default_factory=NullTelemetrySink)
    sre: SREHook = field(default_factory=NoopSRE)
    judge: Judge | None = None
    resolver: EntityResolver = field(default_factory=get_default_resolver)
    ledger: TokenLedger = field(default_factory=TokenLedger)
    observability: Any = None   # src.agents.observability_agent.ObservabilityAgent (created in __post_init__)
    guard: Any = None           # src.agents.red_team_agent.RedTeamGuard (created in __post_init__)
    rca: Any = None             # src.agents.rca_agent.RCAAgent (event-driven; subscribed to the SRE agent's alerts)

    def __post_init__(self) -> None:
        if self.observability is None:
            from src.agents.observability_agent import ObservabilityAgent   # lazy: the agent imports this module

            self.observability = ObservabilityAgent(self.settings)
        if self.guard is None:
            from src.agents.red_team_agent import RedTeamGuard

            self.guard = RedTeamGuard(self.settings, settings_getter=lambda: self.settings)   # reads settings live (PUT /config, tests)

    @property
    def embedder(self) -> Embedder:
        return self.retriever.embedder

    @classmethod
    def build(cls, retriever: HybridRetriever, settings: Settings | None = None, *, llm: LLMRouter | None = None,
              terminology: TerminologyClient | None = None, cache: SemanticCache | bool = True,
              telemetry: TelemetrySink | None = None, sre: SREHook | None = None) -> "Services":
        s = settings or retriever.settings or get_settings()
        sv = cls(
            settings=s, retriever=retriever, llm=llm or get_llm(s), terminology=terminology or InProcessTerminology(),
            cache=(SemanticCache(make_redis(s), retriever.embedder, settings=s) if cache is True else (cache or None)),
            telemetry=telemetry or NullTelemetrySink(), sre=sre or NoopSRE(), judge=make_judge(s), resolver=retriever.resolver)
        if sre is None:
            from src.agents.sre_agent import SREAgent   # lazy: the agent imports this module

            sv.sre = SREAgent(s)
        if hasattr(sv.sre, "bind"):
            sv.sre.bind(sv)   # alerts go to the incidents store behind sv.telemetry
        if s.rca_auto and hasattr(sv.sre, "add_listener"):
            from src.agents.rca_agent import RCAAgent   # lazy: the agent imports config only, but keeps graph import light

            sv.rca = RCAAgent(s, services=sv)
            sv.rca.attach(sv.sre)   # circuit OPEN / recovered -> RCA report
        return sv
