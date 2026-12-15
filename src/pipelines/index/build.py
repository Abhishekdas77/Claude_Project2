"""End-to-end index build: docs -> chunks -> triples -> graph -> communities -> embeddings -> HNSW."""
from __future__ import annotations

import logging
import time
from pathlib import PurePosixPath
from typing import Any

from src.config import Settings, get_settings
from src.pipelines.index.community import Summarizer, detect_communities, get_summarizer, summarize_communities
from src.pipelines.index.embedder import Embedder, entity_text, get_embedder
from src.pipelines.index.graph_store import Node
from src.pipelines.index.state import IndexState
from src.pipelines.ingest.chunker import EntityAwareChunker, validate_pointers
from src.pipelines.ingest.entity_resolver import EntityResolver, get_default_resolver, slugify
from src.pipelines.ingest.loaders import EXT_TYPE, load_bytes
from src.pipelines.ingest.models import Document
from src.pipelines.ingest.triple_extractor import TripleExtractor
from src.storage.blob import BlobStore

log = logging.getLogger(__name__)


def tenant_of(blob_name: str) -> str:
    parts = PurePosixPath(blob_name).parts
    if len(parts) < 2:
        raise ValueError(f"blob name must be <tenant>/...: {blob_name}")
    return parts[0]


def load_documents(blob: BlobStore, container: str, tenants: list[str] | None = None) -> dict[str, list[Document]]:
    out: dict[str, list[Document]] = {}
    for name in blob.list(container):
        if PurePosixPath(name).suffix.lower() not in EXT_TYPE:
            continue
        t = tenant_of(name)
        if tenants and t not in tenants:
            continue
        out.setdefault(t, []).append(load_bytes(blob.get(container, name), PurePosixPath(name).name, t, f"{container}/{name}"))
    return out


def _node_from_id(nid: str, tenant: str, resolver: EntityResolver, chunk_ids: list[str]) -> Node:
    e = resolver.get(nid)
    if e:
        return Node(nid, tenant, e.type, e.name, e.description, list(e.aliases), dict(e.codes), chunk_ids)
    name = nid.split(":", 1)[-1].replace("_", " ")
    return Node(nid, tenant, "Unresolved" if nid.startswith("UNRESOLVED:") else "Entity", name, "", [], {}, chunk_ids)


def build_index(
    docs_by_tenant: dict[str, list[Document]], settings: Settings | None = None, embedder: Embedder | None = None,
    resolver: EntityResolver | None = None, extractor: TripleExtractor | None = None, summarizer: Summarizer | None = None,
) -> tuple[IndexState, dict[str, Any]]:
    s = settings or get_settings()
    t0 = time.perf_counter()
    resolver = resolver or get_default_resolver()
    embedder = embedder or get_embedder(s)
    extractor = extractor or TripleExtractor(resolver=resolver, settings=s)
    summarizer = summarizer or get_summarizer(s)
    chunker = EntityAwareChunker(resolver, settings=s)
    st = IndexState(embedding_model=embedder.name, embedding_dim=embedder.dim)
    stats: dict[str, Any] = {"tenants": {}, "docs": 0, "chunks": 0, "nodes": 0, "edges": 0, "communities": 0, "triples": 0}

    for tenant, docs in sorted(docs_by_tenant.items()):
        ts = time.perf_counter()
        cidx = chunker.chunk_documents(docs)
        bad = validate_pointers(cidx)
        if bad:
            raise RuntimeError(f"chunk pointer integrity violated for {tenant}: {bad[:3]}")
        st.chunks[tenant] = cidx.by_id()
        triples = extractor.extract_chunks(cidx.chunks)

        entity_chunks = {e: sorted(c) for e, c in cidx.entity_to_chunks.items()}
        for nid in sorted(set(entity_chunks) | {t.head for t in triples} | {t.tail for t in triples}):
            st.graph.add_node(_node_from_id(nid, tenant, resolver, entity_chunks.get(nid, [])))
        for t in triples:
            st.graph.add_edge(tenant, t.head, t.relation.value, t.tail, t.weight, [t.provenance], t.method)

        comms = summarize_communities(st.graph, detect_communities(st.graph, tenant), summarizer)
        st.communities[tenant] = {c.community_id: c for c in comms}

        nodes = st.graph.nodes(tenant)
        ent_ids = [n.node_id for n in nodes]
        ent_vecs = embedder.encode([entity_text(n.name, n.type, n.description, n.aliases, n.codes) for n in nodes])
        st.vectors.build("entity", tenant, ent_ids, ent_vecs)
        cm = sorted(st.communities[tenant].values(), key=lambda c: c.community_id)
        st.vectors.build("community", tenant, [c.community_id for c in cm], embedder.encode([c.summary for c in cm]))
        ch = sorted(st.chunks[tenant].values(), key=lambda c: c.chunk_id)
        st.vectors.build("chunk", tenant, [c.chunk_id for c in ch], embedder.encode([c.text for c in ch]))

        stats["tenants"][tenant] = {"docs": len(docs), "chunks": len(ch), "nodes": len(nodes), "edges": len(st.graph.edges(tenant)),
                                    "communities": len(cm), "triples": len(triples), "seconds": round(time.perf_counter() - ts, 2)}
        for k in ("docs", "chunks", "nodes", "edges", "communities", "triples"):
            stats[k] += stats["tenants"][tenant][k]
    stats["embedding_model"] = embedder.name
    stats["seconds"] = round(time.perf_counter() - t0, 2)
    return st, stats
