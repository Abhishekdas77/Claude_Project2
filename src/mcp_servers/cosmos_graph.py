"""mcp-azure-cosmos-graph: READ-ONLY, tenant-scoped graph access over the Cosmos adjacency store.

Tools: get_subgraph, run_graph_query (Cypher/Gremlin-like subset), get_node.
Every tool requires tenant_id and only touches that tenant's partition (single-partition reads).
The server holds a ReadOnlyDocumentStore, so it cannot write even if a tool had a bug.

    python -m src.mcp_servers.cosmos_graph [--transport stdio|streamable-http --port 8102]
"""
from __future__ import annotations

from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from src.mcp_servers.common import check_tenant, check_text, run_cli
from src.mcp_servers.graph_query import HOP_DECAY, AdjacencyAccess, QueryError, render_edge, render_node, run_query
from src.pipelines.ingest.entity_resolver import EntityResolver, get_default_resolver
from src.storage.cosmos import DocumentStore, ReadOnlyDocumentStore, get_document_store


class GraphService:
    def __init__(self, docs: DocumentStore | None = None, resolver: EntityResolver | None = None) -> None:
        self.docs = docs if isinstance(docs, ReadOnlyDocumentStore) else ReadOnlyDocumentStore(docs or get_document_store())
        self.resolver = resolver or get_default_resolver()

    def _access(self, tenant_id: str) -> AdjacencyAccess:
        self.docs.refresh()  # pick up ingests done by another process (local mode)
        return AdjacencyAccess(self.docs, check_tenant(tenant_id))

    def _resolve_seed(self, acc: AdjacencyAccess, seed: str) -> str | None:
        if acc.node(seed):
            return seed
        cid = self.resolver.canonical_id(seed)  # 'Coumadin' / 'RxNorm:11289' -> DRUG:warfarin
        return cid if acc.node(cid) else None

    def get_subgraph(self, seed_entities: list[str], tenant_id: str, max_hops: int = 2, top_k: int = 15) -> dict[str, Any]:
        acc = self._access(tenant_id)
        if not seed_entities or len(seed_entities) > 20:
            raise ValueError("seed_entities must contain 1-20 entities")
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        seeds, missing = [], []
        for s in seed_entities:
            r = self._resolve_seed(acc, check_text(s, "seed entity"))
            (seeds if r else missing).append(r or s)
        depth, edges = acc.k_hop(seeds, max_hops)
        ranked = sorted(edges.values(), key=lambda e: (-(e["weight"] * HOP_DECAY ** (e["hop"] - 1)), e["edge_id"]))
        kept = ranked[:top_k]
        node_ids = {n for e in kept for n in (e["head"], e["tail"])} | set(seeds)
        return {
            "tenant_id": tenant_id, "seeds": list(dict.fromkeys(seeds)), "missing_seeds": missing, "max_hops": max_hops,
            "nodes": [{**{k: v for k, v in render_node(acc.node(n)).items() if k != "chunk_ids"}, "hop": depth.get(n)}  # type: ignore[arg-type]
                      for n in sorted(node_ids) if acc.node(n)],
            "edges": [{**render_edge(e, acc), "hop": e["hop"], "score": round(e["weight"] * HOP_DECAY ** (e["hop"] - 1), 4)} for e in kept],
            "total_candidate_edges": len(ranked), "returned_edges": len(kept),
        }

    def get_node(self, node_id: str, tenant_id: str) -> dict[str, Any]:
        acc = self._access(tenant_id)
        n = acc.node(check_text(node_id, "node_id"))
        if n is None:
            resolved = self._resolve_seed(acc, node_id)
            n = acc.node(resolved) if resolved else None
        if n is None:
            return {"tenant_id": tenant_id, "node_id": node_id, "found": False}
        return {"tenant_id": tenant_id, "found": True, **render_node(n), "aliases": n.get("aliases", []),
                "codes": n.get("codes", {}), "adjacency": n.get("adjacency", {"out": [], "in": []})}

    def run_graph_query(self, query: str, tenant_id: str, limit: int = 50) -> dict[str, Any]:
        return run_query(self._access(tenant_id), query, limit)


def build_server(host: str = "127.0.0.1", port: int = 8102, service: GraphService | None = None) -> FastMCP:
    svc = service or GraphService()
    mcp = FastMCP("mcp-azure-cosmos-graph", host=host, port=port,
                  instructions="Read-only, tenant-scoped access to the clinical knowledge graph. tenant_id is required on every call.")

    @mcp.tool()
    def get_subgraph(
        seed_entities: Annotated[list[str], Field(description="Node ids or names, e.g. ['DRUG:warfarin', 'Coumadin']")],
        tenant_id: Annotated[str, Field(description="hospital_tenant_id partition")],
        max_hops: Annotated[int, Field(ge=1, le=3)] = 2,
        top_k: Annotated[int, Field(ge=1, le=100, description="max edges returned, best first")] = 15,
    ) -> dict[str, Any]:
        """k-hop (1-3) typed subgraph around the seed entities, pruned to the top_k highest-scoring edges."""
        return svc.get_subgraph(seed_entities, tenant_id, max_hops, top_k)

    @mcp.tool()
    def run_graph_query(
        query: Annotated[str, Field(description="Cypher subset ('MATCH (a:Drug {name:\"Coumadin\"})-[r:INTERACTS_WITH]->(b) RETURN b') or Gremlin subset (\"g.V('DRUG:warfarin').out('INTERACTS_WITH').limit(5)\")")],
        tenant_id: Annotated[str, Field(description="hospital_tenant_id partition")],
        limit: Annotated[int, Field(ge=1, le=200)] = 50,
    ) -> dict[str, Any]:
        """Run a read-only query in a safe Cypher/Gremlin-like subset against ONE tenant's graph."""
        return svc.run_graph_query(query, tenant_id, limit)

    @mcp.tool()
    def get_node(
        node_id: Annotated[str, Field(description="canonical node id (or a name/code that resolves to one)")],
        tenant_id: Annotated[str, Field(description="hospital_tenant_id partition")],
    ) -> dict[str, Any]:
        """Fetch one node with its adjacency list and chunk pointers."""
        return svc.get_node(node_id, tenant_id)

    return mcp


def main(argv: list[str] | None = None) -> None:
    run_cli("mcp-azure-cosmos-graph", build_server, 8102, argv)


if __name__ == "__main__":
    main()
