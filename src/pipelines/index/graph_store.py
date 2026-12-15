"""Tenant-partitioned property graph: Entity -[typed, weighted edge]-> Entity.

Every public method takes a tenant_id and only ever touches that tenant's partition, so
a node id such as DRUG:warfarin in HOSP_A and in HOSP_B are two unrelated nodes.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Literal

import networkx as nx

Direction = Literal["out", "in", "both"]
MAX_HOPS_LIMIT = 3


@dataclass
class Node:
    node_id: str
    tenant_id: str
    type: str
    name: str
    description: str = ""
    aliases: list[str] = field(default_factory=list)
    codes: dict[str, str] = field(default_factory=dict)
    chunk_ids: list[str] = field(default_factory=list)  # entity -> chunks pointer


@dataclass
class Edge:
    edge_id: str
    tenant_id: str
    head: str
    relation: str
    tail: str
    weight: float
    provenance: list[str] = field(default_factory=list)  # chunk_ids
    methods: list[str] = field(default_factory=list)

    def other(self, node_id: str) -> str:
        return self.tail if node_id == self.head else self.head


@dataclass
class HopEdge:
    edge: Edge
    hop: int  # 1 = touches a seed


@dataclass
class Subgraph:
    tenant_id: str
    seeds: list[str]
    node_hops: dict[str, int]  # node_id -> min hop distance from any seed
    edges: list[HopEdge]
    missing_seeds: list[str] = field(default_factory=list)


def make_edge_id(tenant_id: str, head: str, relation: str, tail: str) -> str:
    return "E-" + hashlib.sha1(f"{tenant_id}|{head}|{relation}|{tail}".encode()).hexdigest()[:10]


def node_type_from_id(node_id: str) -> str:
    return node_id.split(":", 1)[0].title() if ":" in node_id else "Entity"


class _Partition:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, Edge] = {}
        self.out: dict[str, set[str]] = defaultdict(set)  # node -> edge_ids
        self.inc: dict[str, set[str]] = defaultdict(set)
        self._nx: nx.Graph | None = None
        self._pr: dict[str, float] | None = None

    def invalidate(self) -> None:
        self._nx = self._pr = None


class GraphStore:
    def __init__(self) -> None:
        self._p: dict[str, _Partition] = {}

    # ------------------------------------------------------------ helpers
    def _part(self, tenant_id: str, create: bool = False) -> _Partition | None:
        if not tenant_id:
            raise ValueError("tenant_id is required")
        if create:
            return self._p.setdefault(tenant_id, _Partition())
        return self._p.get(tenant_id)

    def tenants(self) -> list[str]:
        return sorted(self._p)

    # ------------------------------------------------------------ mutation
    def add_node(self, node: Node) -> Node:
        p = self._part(node.tenant_id, create=True)
        assert p is not None
        cur = p.nodes.get(node.node_id)
        if cur is None:
            p.nodes[node.node_id] = node
            p.invalidate()
            return node
        cur.chunk_ids = sorted(set(cur.chunk_ids) | set(node.chunk_ids))
        cur.description = cur.description or node.description
        return cur

    def add_edge(
        self, tenant_id: str, head: str, relation: str, tail: str, weight: float = 0.5,
        provenance: Iterable[str] | str = (), method: str = "rule",
    ) -> Edge:
        p = self._part(tenant_id, create=True)
        assert p is not None
        for nid in (head, tail):
            if nid not in p.nodes:
                p.nodes[nid] = Node(nid, tenant_id, node_type_from_id(nid), nid.split(":", 1)[-1].replace("_", " "))
        prov = [provenance] if isinstance(provenance, str) else list(provenance)
        eid = make_edge_id(tenant_id, head, relation, tail)
        e = p.edges.get(eid)
        if e is None:
            e = Edge(eid, tenant_id, head, relation, tail, float(weight), sorted(set(prov)), [method])
            p.edges[eid] = e
            p.out[head].add(eid)
            p.inc[tail].add(eid)
        else:  # merge duplicate fact seen in several chunks
            e.weight = max(e.weight, float(weight))
            e.provenance = sorted(set(e.provenance) | set(prov))
            e.methods = sorted(set(e.methods) | {method})
        p.invalidate()
        return e

    # ------------------------------------------------------------ reads
    def get_node(self, tenant_id: str, node_id: str) -> Node | None:
        p = self._part(tenant_id)
        return p.nodes.get(node_id) if p else None

    def nodes(self, tenant_id: str) -> list[Node]:
        p = self._part(tenant_id)
        return sorted(p.nodes.values(), key=lambda n: n.node_id) if p else []

    def edges(self, tenant_id: str) -> list[Edge]:
        p = self._part(tenant_id)
        return sorted(p.edges.values(), key=lambda e: e.edge_id) if p else []

    def get_edge(self, tenant_id: str, edge_id: str) -> Edge | None:
        p = self._part(tenant_id)
        return p.edges.get(edge_id) if p else None

    def neighbors(
        self, tenant_id: str, node_id: str, direction: Direction = "both",
        relations: Iterable[str] | None = None,
    ) -> list[tuple[Edge, str]]:
        """(edge, neighbor_id) pairs, strongest first (ties by edge id)."""
        p = self._part(tenant_id)
        if p is None or node_id not in p.nodes:
            return []
        eids: set[str] = set()
        if direction in ("out", "both"):
            eids |= p.out.get(node_id, set())
        if direction in ("in", "both"):
            eids |= p.inc.get(node_id, set())
        rel = set(relations) if relations else None
        edges = [p.edges[i] for i in eids if rel is None or p.edges[i].relation in rel]
        edges.sort(key=lambda e: (-e.weight, e.edge_id))
        return [(e, e.other(node_id)) for e in edges]

    def k_hop(
        self, tenant_id: str, seeds: Iterable[str], max_hops: int = 2,
        relations: Iterable[str] | None = None, max_neighbors: int | None = None,
    ) -> Subgraph:
        """BFS over undirected typed edges. Every node at depth < max_hops is expanded; an
        edge's hop is the depth of the first expansion that traversed it."""
        if not 1 <= max_hops <= MAX_HOPS_LIMIT:
            raise ValueError(f"max_hops must be between 1 and {MAX_HOPS_LIMIT}")
        p = self._part(tenant_id)
        seeds = list(dict.fromkeys(seeds))
        if p is None:
            return Subgraph(tenant_id, [], {}, [], missing_seeds=seeds)
        present = [s for s in seeds if s in p.nodes]
        depth = {s: 0 for s in present}
        frontier = list(present)
        found: dict[str, HopEdge] = {}
        for d in range(max_hops):
            nxt: list[str] = []
            for nid in frontier:
                pairs = self.neighbors(tenant_id, nid, "both", relations)
                if max_neighbors is not None:
                    pairs = pairs[:max_neighbors]
                for e, other in pairs:
                    found.setdefault(e.edge_id, HopEdge(e, d + 1))
                    if other not in depth:
                        depth[other] = d + 1
                        nxt.append(other)
            frontier = nxt
        edges = sorted(found.values(), key=lambda h: (h.hop, -h.edge.weight, h.edge.edge_id))
        return Subgraph(tenant_id, present, depth, edges, [s for s in seeds if s not in p.nodes])

    # ------------------------------------------------------------ analytics
    def to_networkx(self, tenant_id: str) -> nx.Graph:
        p = self._part(tenant_id)
        if p is None:
            return nx.Graph()
        if p._nx is None:
            g = nx.Graph()
            g.add_nodes_from(p.nodes)
            for e in p.edges.values():
                w = e.weight + (g[e.head][e.tail]["weight"] if g.has_edge(e.head, e.tail) else 0.0)
                g.add_edge(e.head, e.tail, weight=w)
            p._nx = g
        return p._nx

    def degree(self, tenant_id: str) -> dict[str, int]:
        p = self._part(tenant_id)
        if p is None:
            return {}
        return {n: len(p.out.get(n, ())) + len(p.inc.get(n, ())) for n in p.nodes}

    def pagerank(self, tenant_id: str) -> dict[str, float]:
        p = self._part(tenant_id)
        if p is None or not p.nodes:
            return {}
        if p._pr is None:
            p._pr = nx.pagerank(self.to_networkx(tenant_id), weight="weight")
        return p._pr

    def adjacency(self, tenant_id: str, node_id: str) -> dict[str, list[dict[str, Any]]]:
        """Adjacency list for persistence: outgoing and incoming typed edges."""
        def row(e: Edge, target: str) -> dict[str, Any]:
            return {"edge_id": e.edge_id, "relation": e.relation, "target": target, "weight": e.weight}
        return {
            "out": [row(e, o) for e, o in self.neighbors(tenant_id, node_id, "out")],
            "in": [row(e, o) for e, o in self.neighbors(tenant_id, node_id, "in")],
        }

    # ------------------------------------------------------------ snapshot
    def to_snapshot(self, tenant_id: str) -> dict[str, Any]:
        return {
            "tenant_id": tenant_id,
            "nodes": [asdict(n) for n in self.nodes(tenant_id)],
            "edges": [asdict(e) for e in self.edges(tenant_id)],
        }

    @classmethod
    def from_snapshot(cls, snap: dict[str, Any], into: "GraphStore | None" = None) -> "GraphStore":
        g = into or cls()
        for n in snap["nodes"]:
            g.add_node(Node(**n))
        for e in snap["edges"]:
            g.add_edge(snap["tenant_id"], e["head"], e["relation"], e["tail"], e["weight"],
                       e["provenance"], (e.get("methods") or ["rule"])[0])
            ed = g.get_edge(snap["tenant_id"], e["edge_id"])
            if ed:
                ed.methods = list(e.get("methods", ed.methods))
        return g
