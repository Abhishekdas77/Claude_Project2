"""Persist/restore index state.

Blob  : graph snapshots (per tenant, versioned + latest). Raw docs live in the raw-docs container.
Cosmos: graph_nodes (nodes + adjacency lists, and communities as doc_type=community),
        graph_edges, chunks, embeddings (3 granularities; vector field for DiskANN).
All documents carry hospital_tenant_id; every read/write is scoped to one tenant.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict
from typing import Iterable

import numpy as np

from src.config import Settings, get_settings
from src.pipelines.index.community import Community
from src.pipelines.index.embedder import GRANULARITIES
from src.pipelines.index.graph_store import GraphStore, Node
from src.pipelines.index.state import IndexState
from src.pipelines.ingest.models import Chunk
from src.storage.blob import BlobStore
from src.storage.cosmos import PARTITION_KEY_FIELD as PK, DocumentStore

VEC_DECIMALS = 6


class IndexPersistence:
    def __init__(self, docs: DocumentStore, blob: BlobStore, settings: Settings | None = None) -> None:
        self.docs, self.blob = docs, blob
        self.s = settings or get_settings()

    # ------------------------------------------------------------------ save
    def save(self, state: IndexState, tenants: Iterable[str] | None = None) -> dict[str, int]:
        counts = {"graph_nodes": 0, "communities": 0, "graph_edges": 0, "chunks": 0, "embeddings": 0, "snapshots": 0}
        run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for t in tenants or state.tenants():
            g = state.graph
            nodes = [{
                "id": n.node_id, PK: t, "doc_type": "node", "type": n.type, "name": n.name,
                "description": n.description, "aliases": n.aliases, "codes": n.codes, "chunk_ids": n.chunk_ids,
                "adjacency": g.adjacency(t, n.node_id),
            } for n in g.nodes(t)]
            comms = [{"id": c.community_id, PK: t, "doc_type": "community", "level": c.level, "node_ids": c.node_ids,
                      "edge_ids": c.edge_ids, "summary": c.summary, "parent_id": c.parent_id}
                     for c in state.communities.get(t, {}).values()]
            edges = [{"id": e.edge_id, PK: t, "head": e.head, "relation": e.relation, "tail": e.tail,
                      "weight": e.weight, "provenance": e.provenance, "methods": e.methods} for e in g.edges(t)]
            chunks = [{**c.model_dump(), "id": c.chunk_id, PK: t} for c in state.chunks.get(t, {}).values()]
            emb: list[dict] = []
            for gran in GRANULARITIES:
                ids, mat = state.vectors.export(gran, t)
                emb += [{"id": f"{gran}|{i}", PK: t, "granularity": gran, "item_id": i,
                         "vector": np.round(v, VEC_DECIMALS).tolist(), "dim": int(mat.shape[1]),
                         "model": state.embedding_model} for i, v in zip(ids, mat)]
            counts["graph_nodes"] += self.docs.bulk_upsert("graph_nodes", nodes)
            counts["communities"] += self.docs.bulk_upsert("graph_nodes", comms)
            counts["graph_edges"] += self.docs.bulk_upsert("graph_edges", edges)
            counts["chunks"] += self.docs.bulk_upsert("chunks", chunks)
            counts["embeddings"] += self.docs.bulk_upsert("embeddings", emb)

            snap = {**g.to_snapshot(t), "run_id": run_id, "embedding_model": state.embedding_model,
                    "communities": [asdict(c) for c in state.communities.get(t, {}).values()]}
            data = json.dumps(snap, separators=(",", ":")).encode()
            for name in (f"{t}/graph_snapshot_{run_id}.json", f"{t}/graph_snapshot_latest.json"):
                self.blob.put(self.s.azure_blob_container_snapshots, name, data)
            counts["snapshots"] += 1
        self.docs.flush()
        return counts

    # ------------------------------------------------------------------ load
    def load(self, tenants: Iterable[str]) -> IndexState:
        st = IndexState()
        for t in tenants:
            for d in self.docs.query("graph_nodes", t, {"doc_type": "node"}):
                st.graph.add_node(Node(d["id"], t, d["type"], d["name"], d["description"], d["aliases"], d["codes"], d["chunk_ids"]))
            for d in self.docs.query("graph_edges", t):
                e = st.graph.add_edge(t, d["head"], d["relation"], d["tail"], d["weight"], d["provenance"])
                e.methods = list(d.get("methods", e.methods))
            st.chunks[t] = {d["id"]: Chunk(**{k: v for k, v in d.items() if k in Chunk.model_fields}) for d in self.docs.query("chunks", t)}
            st.communities[t] = {d["id"]: Community(d["id"], t, d["level"], d["node_ids"], d["summary"], d["edge_ids"], d.get("parent_id"))
                                 for d in self.docs.query("graph_nodes", t, {"doc_type": "community"})}
            for gran in GRANULARITIES:
                rows = sorted(self.docs.query("embeddings", t, {"granularity": gran}), key=lambda r: r["item_id"])
                if rows:
                    st.vectors.build(gran, t, [r["item_id"] for r in rows], np.asarray([r["vector"] for r in rows], dtype=np.float32))
                    st.embedding_model, st.embedding_dim = rows[0]["model"], rows[0]["dim"]
        return st
