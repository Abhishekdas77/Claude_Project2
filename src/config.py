"""Central settings. All values are env-overridable (see .env.example)."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Hyperparameters exposed (read/write) through the API.
HYPERPARAMETER_FIELDS = (
    "chunk_size",
    "chunk_overlap",
    "max_hops",
    "top_k_edges",
    "rrf_k",
    "synthesis_temperature",
    "extraction_temperature",
    "cache_threshold",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- backend switch ---
    backend: Literal["local", "azure"] = "local"
    local_data_dir: str = "data/local"
    log_level: str = "INFO"

    # --- hyperparameters ---
    chunk_size: int = Field(500, gt=0)
    chunk_overlap: int = Field(50, ge=0)
    max_hops: int = 2
    top_k_edges: int = Field(15, gt=0)
    rrf_k: int = Field(60, gt=0)
    synthesis_temperature: float = Field(0.0, ge=0.0, le=2.0)
    extraction_temperature: float = Field(0.1, ge=0.0, le=2.0)
    cache_threshold: float = Field(0.94, ge=0.0, le=1.0)

    # --- models ---
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_mode: Literal["bge", "hash"] = "bge"  # hash = fast offline stand-in (tests/dev)
    embedding_batch_size: int = Field(32, gt=0)
    llm_mode: Literal["mock", "live"] = "mock"  # mock = offline deterministic LLM
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o"
    llm_fallback_model: str = "gpt-4o-mini"
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: SecretStr | None = None
    azure_openai_api_version: str = "2024-10-21"

    # --- workflow (LangGraph) ---
    faithfulness_threshold: float = Field(0.95, ge=0.0, le=1.0)   # verify node loops back to retrieve below this
    max_retries: int = Field(2, ge=0, le=5)                        # verify -> retrieve cycles per request
    context_token_budget: int = Field(1500, gt=0)                  # tiktoken budget for the evidence given to the LLM
    max_context_chunks: int = Field(4, ge=0, le=20)                # parent chunks (after re-ranking) allowed into the prompt
    compress_chunks: bool = False                                   # keep only the relevant sentences of each parent chunk in the prompt
    max_sentences_per_chunk: int = Field(3, ge=1, le=20)
    cache_ttl_s: int = Field(3600, gt=0)                           # semantic cache entry lifetime
    naive_baseline_chunks: int = Field(5, gt=0)                    # N for the token ledger's naive 'top-N chunks stuffed' baseline

    # --- SRE agent: circuit breaker thresholds (all env-overridable) ---
    sre_window_s: float = Field(60.0, gt=0)              # rolling window for P95 / 429 rates
    sre_min_samples: int = Field(5, ge=1)                # no decisions below this many pipeline requests in the window
    sre_p95_warn_ms: float = Field(2500.0, gt=0)         # P95 >= warn -> throttle (max_hops 1, aggressive cache)
    sre_p95_open_ms: float = Field(5000.0, gt=0)         # P95 >= open -> circuit OPEN
    sre_llm_429_warn: float = Field(0.20, ge=0, le=1)    # share of requests whose primary LLM call got HTTP 429 -> fallback model
    sre_llm_429_open: float = Field(0.50, ge=0, le=1)
    sre_cosmos_429_warn: float = Field(0.10, ge=0, le=1)  # share of requests hit by Cosmos 429 / RU throttling
    sre_cosmos_429_open: float = Field(0.30, ge=0, le=1)
    sre_failure_open: float = Field(0.50, ge=0, le=1)    # share of requests that ended degraded
    sre_open_cooldown_s: float = Field(30.0, ge=0)       # OPEN -> HALF_OPEN after this long
    sre_half_open_probes: int = Field(3, ge=1)           # probes admitted in HALF_OPEN; all must succeed to CLOSE
    sre_aggressive_cache_delta: float = Field(0.06, ge=0, le=0.5)   # throttled/open: cache threshold lowered by this much
    sre_aggressive_cache_ttl_x: float = Field(4.0, ge=1)             # ... and new entries live this many times longer

    # --- chaos hook (demo / game-day). Nothing is injected unless CHAOS_ENABLED=true ---
    chaos_enabled: bool = False
    chaos_latency_ms: float = Field(0.0, ge=0)           # added to every retrieval (graph traversal / Cosmos stage)
    chaos_llm_429_rate: float = Field(0.0, ge=0, le=1)   # probability the primary LLM call fails with HTTP 429
    chaos_fallback_429_too: bool = False                 # storm hits the fallback model as well (-> degraded answers)
    chaos_cosmos_429_rate: float = Field(0.0, ge=0, le=1)  # probability a retrieval fails with Cosmos 429 / RU exhausted
    chaos_mcp_timeout_rate: float = Field(0.0, ge=0, le=1)  # probability an MCP tool call (entity linking) times out

    # --- Red Team guard (src/agents/red_team_agent.py) ---
    guard_llm_classifier: Literal["off", "suspicious", "always"] = "suspicious"   # LLM classifier (temperature 0) after the heuristics
    guard_llm_threshold: float = Field(0.6, ge=0, le=1)       # refuse when the classifier says non-benign with >= this confidence
    guard_llm_timeout_s: float = Field(8.0, gt=0)
    guard_fail_closed_score: int = Field(2, ge=1)             # suspicion score at/above which a classifier failure means REFUSE

    # --- RCA agent ---
    rca_auto: bool = True                                 # generate an RCA when the SRE agent raises a critical alert (circuit OPEN)
    rca_dir: str = "docs/rca"                             # timestamped reports (relative paths resolve against the repo root)
    rca_latest_path: str = "docs/RCA_report.md"           # the newest report is mirrored here; served by GET /rca/latest
    rca_lookback_s: int = Field(900, gt=0)                # evidence window before the triggering alert
    rca_cooldown_s: float = Field(120.0, ge=0)            # debounce for OPEN-triggered reports
    rca_max_traces: int = Field(100, ge=1, le=100)        # traces pulled per tenant from mcp-telemetry-store

    # --- observability sinks ---
    applicationinsights_connection_string: SecretStr | None = None   # Azure Monitor (backend=azure); blank => disabled
    telemetry_file_sink: bool = True                     # backend=local: also append traces to <local_data_dir>/telemetry/traces.jsonl
    telemetry_queue_size: int = Field(1000, gt=0)        # bounded async queue; overflow is dropped + counted, never blocks
    telemetry_rolling_window: int = Field(200, gt=0)     # requests in the rolling faithfulness / recall / cache windows

    # --- HTTP API ---
    # "name=secret:role:TENANT1|TENANT2" comma-separated; role admin|user; tenants '*' = all. Empty => every protected route returns 401.
    api_keys: SecretStr | None = None
    rate_limit_per_min: int = Field(120, gt=0)        # per API key (in-process sliding window; per replica)
    cors_origins: str = "http://localhost:3000,http://localhost:5173"
    request_timeout_s: float = Field(30.0, gt=0)

    # --- MCP servers / client ---
    mcp_transport: Literal["stdio", "http"] = "stdio"
    mcp_clinical_terminology_url: str = "http://127.0.0.1:8101/mcp"
    mcp_cosmos_graph_url: str = "http://127.0.0.1:8102/mcp"
    mcp_telemetry_store_url: str = "http://127.0.0.1:8103/mcp"
    mcp_timeout_s: float = Field(15.0, gt=0)
    mcp_retries: int = Field(2, ge=0, le=5)
    mcp_allowed_tenants: str = ""  # comma-separated allowlist for MCP servers; empty = any well-formed tenant id

    # --- redis (fakeredis when backend=local or url unset) ---
    redis_url: str | None = None

    # --- azure storage / cosmos ---
    azure_storage_connection_string: SecretStr | None = None
    azure_blob_container_raw: str = "raw-docs"
    azure_blob_container_snapshots: str = "graph-snapshots"
    cosmos_endpoint: str | None = None
    cosmos_key: SecretStr | None = None
    cosmos_database: str = "healthcare_graph"

    @field_validator("max_hops")
    @classmethod
    def _hops_in_range(cls, v: int) -> int:
        if not 1 <= v <= 3:
            raise ValueError("max_hops must be between 1 and 3")
        return v

    @model_validator(mode="after")
    def _overlap_lt_size(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")
        return self

    def hyperparameters(self) -> dict[str, int | float]:
        return {k: getattr(self, k) for k in HYPERPARAMETER_FIELDS}


@lru_cache
def get_settings() -> Settings:
    return Settings()
