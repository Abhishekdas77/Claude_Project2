"""Local wiring helper: load the persisted index (data/local, from `make ingest`) into a HybridRetriever + Services."""
from __future__ import annotations

from src.config import Settings, get_settings
from src.graph.services import RepoTelemetrySink, Services
from src.mcp_servers.telemetry_store import TelemetryRepo
from src.pipelines.index import HybridRetriever, IndexPersistence
from src.pipelines.index.embedder import get_embedder
from src.storage.blob import get_blob_store
from src.storage.cosmos import get_document_store

TENANTS = ("HOSP_A", "HOSP_B", "HOSP_C")


def build_local_services(settings: Settings | None = None, tenants: tuple[str, ...] = TENANTS) -> Services:
    s = settings or get_settings()
    docs = get_document_store(s)
    state = IndexPersistence(docs, get_blob_store(s), s).load(tenants)
    if not state.tenants():
        raise RuntimeError("no indexed data found - run `make ingest` first")
    emb = get_embedder(s)
    if state.embedding_model and emb.name != state.embedding_model:   # fail at startup, not as degraded answers at query time
        raise RuntimeError(f"embedder mismatch: index built with {state.embedding_model!r}, current {emb.name!r} "
                           f"(set EMBEDDING_MODE / EMBEDDING_MODEL to match, or re-run `make ingest`)")
    retriever = HybridRetriever(state, emb, settings=s)
    return Services.build(retriever, s, telemetry=RepoTelemetrySink(TelemetryRepo(docs)))
