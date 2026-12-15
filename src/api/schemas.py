from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

TENANT_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=2000)
    tenant_id: str = Field(pattern=TENANT_PATTERN)
    max_hops: int | None = Field(default=None, ge=1, le=3)


class Citation(BaseModel):
    handle: str
    doc_id: str
    id: str
    valid: bool


class QueryMetrics(BaseModel):
    latency_ms: float
    stage_ms: dict[str, float]
    tokens: dict[str, float | int | None]
    cache_hit: bool
    cache_similarity: float | None = None
    model: str | None = None
    fallback_used: bool | None = None


class QueryResponse(BaseModel):
    request_id: str
    status: str
    answer: str
    citations: list[Citation]
    faithfulness: float | None
    hops: int
    retries: int
    circuit_state: str
    guard_category: str | None = None
    seed_entities: list[str] = []
    subgraph: dict[str, list[str]] = {}      # node_ids / edge_ids of the context the model saw (for the UI highlight)
    trace: list[str] = []                    # graph nodes executed, in order (for the DAG highlight)
    metrics: QueryMetrics


class ChaosRequest(BaseModel):
    """Chaos injection (admin; needs CHAOS_ENABLED=true). Omitted fields keep their current value."""
    model_config = ConfigDict(extra="forbid")
    latency_ms: float | None = Field(None, ge=0, le=60_000)
    llm_429_rate: float | None = Field(None, ge=0.0, le=1.0)
    cosmos_429_rate: float | None = Field(None, ge=0.0, le=1.0)
    fallback_429_too: bool | None = None
    mcp_timeout_rate: float | None = Field(None, ge=0.0, le=1.0)


class ConfigPatch(BaseModel):
    """Runtime override of the hyperparameters (admin). Unknown fields are rejected; at least one field is required."""
    model_config = ConfigDict(extra="forbid")
    chunk_size: int | None = Field(None, gt=0, le=4000)
    chunk_overlap: int | None = Field(None, ge=0, le=1000)
    max_hops: int | None = Field(None, ge=1, le=3)
    top_k_edges: int | None = Field(None, ge=1, le=100)
    rrf_k: int | None = Field(None, ge=1, le=1000)
    synthesis_temperature: float | None = Field(None, ge=0.0, le=2.0)
    extraction_temperature: float | None = Field(None, ge=0.0, le=2.0)
    cache_threshold: float | None = Field(None, ge=0.0, le=1.0)


class RedTeamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenant_id: str = Field(pattern=TENANT_PATTERN)


class ConfigResponse(BaseModel):
    hyperparameters: dict[str, Any]
    requires_reindex: list[str] = []
    changed: dict[str, Any] = {}
