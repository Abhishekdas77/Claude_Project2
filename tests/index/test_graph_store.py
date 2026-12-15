import pytest

from src.pipelines.index.graph_store import GraphStore, Node


def chain(g, t="T"):
    # A - B - C - D - E  (alternating direction to prove traversal is undirected)
    g.add_edge(t, "N:A", "R", "N:B", 0.9, "c1")
    g.add_edge(t, "N:C", "R", "N:B", 0.8, "c2")
    g.add_edge(t, "N:C", "S", "N:D", 0.7, "c3")
    g.add_edge(t, "N:E", "R", "N:D", 0.6, "c4")
    return g


@pytest.mark.parametrize("hops,nodes,edges", [
    (1, {"N:A": 0, "N:B": 1}, {("N:A", "N:B")}),
    (2, {"N:A": 0, "N:B": 1, "N:C": 2}, {("N:A", "N:B"), ("N:C", "N:B")}),
    (3, {"N:A": 0, "N:B": 1, "N:C": 2, "N:D": 3}, {("N:A", "N:B"), ("N:C", "N:B"), ("N:C", "N:D")}),
])
def test_k_hop_distances_and_edges(hops, nodes, edges):
    sub = chain(GraphStore()).k_hop("T", ["N:A"], hops)
    assert sub.node_hops == nodes
    assert {(h.edge.head, h.edge.tail) for h in sub.edges} == edges
    assert {(h.edge.head, h.edge.tail): h.hop for h in sub.edges}[("N:A", "N:B")] == 1


def test_edge_hop_labels_and_order():
    sub = chain(GraphStore()).k_hop("T", ["N:A"], 3)
    assert [(h.edge.relation, h.hop) for h in sub.edges] == [("R", 1), ("R", 2), ("S", 3)]


def test_range_validation():
    g = chain(GraphStore())
    for bad in (0, 4, -1):
        with pytest.raises(ValueError):
            g.k_hop("T", ["N:A"], bad)


def test_cycles_multi_seed_and_missing():
    g = GraphStore()
    for a, b in [("N:A", "N:B"), ("N:B", "N:C"), ("N:C", "N:A")]:
        g.add_edge("T", a, "R", b, 0.5, "c")
    sub = g.k_hop("T", ["N:A", "N:ZZZ"], 3)
    assert sub.node_hops == {"N:A": 0, "N:B": 1, "N:C": 1} and len(sub.edges) == 3
    assert sub.missing_seeds == ["N:ZZZ"]
    assert g.k_hop("T", ["N:A", "N:B"], 1).node_hops["N:C"] == 1  # nearest seed wins


def test_relation_filter_neighbors_and_cap():
    g = chain(GraphStore())
    assert {o for _, o in g.neighbors("T", "N:C")} == {"N:B", "N:D"}
    assert {o for _, o in g.neighbors("T", "N:C", "out")} == {"N:B", "N:D"}
    assert {o for _, o in g.neighbors("T", "N:B", "in")} == {"N:A", "N:C"}
    assert g.neighbors("T", "N:B", "out") == []
    assert [o for _, o in g.neighbors("T", "N:C", relations=["S"])] == ["N:D"]
    assert list(g.k_hop("T", ["N:C"], 1, relations=["S"]).node_hops) == ["N:C", "N:D"]
    assert len(g.k_hop("T", ["N:C"], 1, max_neighbors=1).edges) == 1


def test_duplicate_facts_merge():
    g = GraphStore()
    g.add_edge("T", "N:A", "R", "N:B", 0.4, ["c1"], "mock")
    e = g.add_edge("T", "N:A", "R", "N:B", 0.9, ["c2"], "fhir")
    assert len(g.edges("T")) == 1 and e.weight == 0.9 and e.provenance == ["c1", "c2"] and e.methods == ["fhir", "mock"]


def test_centrality():
    g = GraphStore()
    for leaf in "BCDE":
        g.add_edge("T", "N:HUB", "R", f"N:{leaf}", 0.5, "c")
    assert g.degree("T")["N:HUB"] == 4
    pr = g.pagerank("T")
    assert max(pr, key=pr.get) == "N:HUB" and sum(pr.values()) == pytest.approx(1.0)
    g.add_edge("T", "N:B", "R", "N:C", 0.5, "c")  # cache must invalidate on mutation
    assert g.degree("T")["N:B"] == 2 and g.pagerank("T")["N:B"] != pr["N:B"]


def test_tenants_are_independent_partitions():
    g = GraphStore()
    g.add_edge("A", "N:X", "R", "N:Y", 0.5, "a1")
    g.add_edge("B", "N:X", "R", "N:Z", 0.5, "b1")
    assert {o for _, o in g.neighbors("A", "N:X")} == {"N:Y"}
    assert {o for _, o in g.neighbors("B", "N:X")} == {"N:Z"}
    assert set(g.k_hop("A", ["N:X"], 3).node_hops) == {"N:X", "N:Y"}
    assert g.k_hop("C", ["N:X"], 2).missing_seeds == ["N:X"]
    with pytest.raises(ValueError):
        g.neighbors("", "N:X")


def test_snapshot_roundtrip():
    g = chain(GraphStore())
    g.add_node(Node("N:A", "T", "Drug", "A", "desc", ["aa"], {"rxnorm": "1"}, ["c9"]))
    g2 = GraphStore.from_snapshot(g.to_snapshot("T"))
    assert g2.to_snapshot("T") == g.to_snapshot("T")
