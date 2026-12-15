import json

import pytest

from src.mcp_servers.cosmos_graph import GraphService
from src.mcp_servers.graph_query import AdjacencyAccess, QueryError, parse_cypher, parse_gremlin, run_query
from src.pipelines.index.graph_store import GraphStore
from src.pipelines.index import IndexPersistence
from src.storage.blob import LocalBlobStore
from src.storage.cosmos import InMemoryDocumentStore, ReadOnlyDocumentStore
from tests.index.conftest import SETTINGS
from tests.mcp.helpers import err, ok, open_session

MOD = "src.mcp_servers.cosmos_graph"


@pytest.fixture
def svc(seeded_dir):
    store = InMemoryDocumentStore(persist_dir=seeded_dir / "cosmos")
    return GraphService(store), store


# ------------------------------------------------------------------ real servers, every tool, both transports
@pytest.mark.parametrize("kind", ["stdio", "http"])
async def test_every_tool_over_transport(kind, server_env):
    async with open_session(kind, MOD, server_env) as s:
        assert {t.name for t in (await s.list_tools()).tools} == {"get_subgraph", "run_graph_query", "get_node"}

        sg = await ok(s, "get_subgraph", seed_entities=["Coumadin"], tenant_id="HOSP_A", max_hops=2, top_k=10)
        assert sg["seeds"] == ["DRUG:warfarin"] and 0 < sg["returned_edges"] <= 10
        assert {n["id"] for n in sg["nodes"]} >= {"DRUG:warfarin", "ENZYME:cyp2c9"}
        assert all(e["hop"] <= 2 and e["provenance"] for e in sg["edges"])
        assert all(p.startswith("hosp_a_") for e in sg["edges"] for p in e["provenance"])  # evidence is HOSP_A's own

        node = await ok(s, "get_node", node_id="DRUG:apixaban", tenant_id="HOSP_A")
        assert node["found"] and node["name"] == "apixaban" and node["codes"]["rxnorm"] == "1364430"
        assert {a["relation"] for a in node["adjacency"]["out"] + node["adjacency"]["in"]} >= {"METABOLIZED_BY", "REQUIRES_PRIOR_AUTH"}
        assert not (await ok(s, "get_node", node_id="DRUG:nonexistent", tenant_id="HOSP_A"))["found"]

        q = await ok(s, "run_graph_query", tenant_id="HOSP_A", query=(
            "MATCH (a:Drug {name:'Diflucan'})-[r:INHIBITS_ENZYME]->(e:Enzyme)<-[m:METABOLIZED_BY]-(b:Drug) RETURN a, e, b"))
        assert q["language"] == "cypher" and {r["b"]["id"] for r in q["rows"]} >= {"DRUG:apixaban", "DRUG:warfarin"}
        g = await ok(s, "run_graph_query", tenant_id="HOSP_A", query="g.V('DRUG:fluconazole').out('INHIBITS_ENZYME').in('METABOLIZED_BY').dedup().values('id')")
        assert g["language"] == "gremlin" and "DRUG:apixaban" in g["rows"]


# ------------------------------------------------------------------ tenant isolation
async def test_tenant_isolation(server_env):
    async with open_session("stdio", MOD, server_env) as s:
        # rivaroxaban exists only in HOSP_C's corpus
        assert (await ok(s, "get_node", node_id="DRUG:rivaroxaban", tenant_id="HOSP_C"))["found"]
        for t in ("HOSP_A", "HOSP_B"):
            assert not (await ok(s, "get_node", node_id="DRUG:rivaroxaban", tenant_id=t))["found"]
            assert (await ok(s, "get_node", node_id="Xarelto", tenant_id=t))["found"] is False
        q = "MATCH (a {id:'DRUG:rivaroxaban'})-[r]-(b) RETURN b"
        assert (await ok(s, "run_graph_query", tenant_id="HOSP_C", query=q))["row_count"] > 0
        assert (await ok(s, "run_graph_query", tenant_id="HOSP_A", query=q))["row_count"] == 0
        assert (await ok(s, "run_graph_query", tenant_id="HOSP_A", query="g.V().has('name','rivaroxaban').count()"))["rows"] == [{"count": 0}]
        # same node id, different tenants -> different neighbourhoods and different evidence
        a = await ok(s, "get_subgraph", seed_entities=["DRUG:warfarin"], tenant_id="HOSP_A", max_hops=1, top_k=50)
        b = await ok(s, "get_subgraph", seed_entities=["DRUG:warfarin"], tenant_id="HOSP_B", max_hops=1, top_k=50)
        assert {e["edge_id"] for e in a["edges"]} != {e["edge_id"] for e in b["edges"]}
        assert all(p.startswith("hosp_b_") for e in b["edges"] for p in e["provenance"])
        # a full-graph scan only ever returns the caller's tenant
        scan = await ok(s, "run_graph_query", tenant_id="HOSP_B", query="g.V().limit(200)")
        assert scan["row_count"] > 10 and all(set(n["chunk_ids"]) and all(c.startswith("hosp_b_") for c in n["chunk_ids"]) for n in scan["rows"] if n["chunk_ids"])
        # unknown / malformed tenants
        assert (await ok(s, "get_subgraph", seed_entities=["DRUG:warfarin"], tenant_id="NOPE"))["nodes"] == []
        assert "tenant_id" in await err(s, "get_node", node_id="DRUG:warfarin", tenant_id="")
        assert "tenant_id" in await err(s, "run_graph_query", query="g.V()", tenant_id="a/b")
        # tenant cannot be smuggled in through the query language
        assert "unsupported node property" in await err(s, "run_graph_query", tenant_id="HOSP_A", query="MATCH (a {tenant_id:'HOSP_C'}) RETURN a")
        assert "has(key, value)" in await err(s, "run_graph_query", tenant_id="HOSP_A", query="g.V().has('hospital_tenant_id','HOSP_C')")


async def test_allowlist(server_env):
    async with open_session("stdio", MOD, {**server_env, "MCP_ALLOWED_TENANTS": "HOSP_A,HOSP_B"}) as s:
        assert (await ok(s, "get_node", node_id="DRUG:warfarin", tenant_id="HOSP_A"))["found"]
        assert "not permitted" in await err(s, "get_node", node_id="DRUG:rivaroxaban", tenant_id="HOSP_C")


# ------------------------------------------------------------------ read-only guarantees
def test_read_only_store_and_no_mutation(svc):
    service, store = svc
    ro = service.docs
    assert isinstance(ro, ReadOnlyDocumentStore)
    for call in (lambda: ro.upsert("graph_nodes", {"id": "x", "hospital_tenant_id": "HOSP_A"}),
                 lambda: ro.delete("graph_nodes", "DRUG:warfarin", "HOSP_A"),
                 lambda: ro.bulk_upsert("chunks", [])):
        with pytest.raises(PermissionError):
            call()
    before = {c: len(store.query(c, "HOSP_A")) for c in ("graph_nodes", "graph_edges", "chunks", "embeddings")}
    for q in ["MATCH (a)-[r]-(b) RETURN a, r, b", "g.V().out().out().dedup().count()"]:
        service.run_graph_query(q, "HOSP_A", 200)
    assert before == {c: len(store.query(c, "HOSP_A")) for c in before}


@pytest.mark.parametrize("q", [
    "MATCH (a) DELETE a", "MATCH (a) SET a.name = 'x' RETURN a", "CREATE (a:Drug {id:'X'})", "MATCH (a) DETACH DELETE a",
    "MERGE (a:Drug {id:'X'})", "MATCH (a) REMOVE a.name RETURN a", "MATCH (a) WITH a RETURN a", "MATCH (a) CALL db.labels() RETURN a",
    "g.V().drop()", "g.addV('Drug')", "g.V().property('name','x')", "g.V().addE('X').to(g.V())", "g.V().sideEffect(drop())",
    "DROP DATABASE", "SELECT * FROM c", "MATCH (a)-[r]->(b)-[s]->(c)-[t]->(d)-[u]->(e) RETURN a",
    "MATCH (a) RETURN b", "MATCH (a)-[r]->(b) WHERE r.password = 'x' RETURN a", "g.V().out().out().out().out()",
    "g.V().limit(-1)", "MATCH (a) RETURN a LIMIT 0", "MATCH (a) RETURN a; MATCH (b) RETURN b", "g.V().foo()", "x" * 600,
])
def test_unsafe_or_unsupported_queries_rejected(svc, q):
    service, _ = svc
    with pytest.raises(QueryError):
        service.run_graph_query(q, "HOSP_A")


def test_limits_enforced(svc):
    service, _ = svc
    with pytest.raises(QueryError):
        service.run_graph_query("g.V()", "HOSP_A", limit=1000)
    assert service.run_graph_query("g.V()", "HOSP_A", limit=3)["row_count"] == 3
    r = service.run_graph_query("MATCH (a) RETURN a LIMIT 5", "HOSP_A")
    assert r["row_count"] == 5 and r["truncated"]


# ------------------------------------------------------------------ query semantics
def test_cypher_semantics(svc):
    service, _ = svc
    q = lambda s: service.run_graph_query(s, "HOSP_A", 200)
    # direction
    out = q("MATCH (a {id:'DRUG:warfarin'})-[r:METABOLIZED_BY]->(e) RETURN e")
    assert [r["e"]["id"] for r in out["rows"]] == ["ENZYME:cyp2c9"]
    assert q("MATCH (a {id:'DRUG:warfarin'})<-[r:METABOLIZED_BY]-(e) RETURN e")["row_count"] == 0
    assert q("MATCH (a {id:'DRUG:warfarin'})-[r:METABOLIZED_BY]-(e) RETURN e")["row_count"] == 1
    # alias matching, label filter, multi rel types, WHERE on edge + node props
    assert q("MATCH (a:Drug {name:'Coumadin'}) RETURN a")["rows"][0]["a"]["id"] == "DRUG:warfarin"
    assert q("MATCH (a:Condition {name:'Coumadin'}) RETURN a")["row_count"] == 0
    both = q("MATCH (a {id:'DRUG:fluconazole'})-[r:INHIBITS_ENZYME|INTERACTS_WITH]->(b) RETURN r, b")
    assert {r["r"]["relation"] for r in both["rows"]} == {"INHIBITS_ENZYME", "INTERACTS_WITH"}
    hi = q("MATCH (a {id:'DRUG:fluconazole'})-[r]->(b) WHERE r.weight >= 0.8 AND b.type = 'Enzyme' RETURN b")
    assert hi["row_count"] and all(r["b"]["type"] == "Enzyme" for r in hi["rows"])
    # 2 hops, no edge reuse: fluconazole -> enzyme <- substrate
    two = q("MATCH (a {id:'DRUG:fluconazole'})-[r1:INHIBITS_ENZYME]->(e)<-[r2:METABOLIZED_BY]-(c) RETURN c")
    assert {r["c"]["id"] for r in two["rows"]} >= {"DRUG:apixaban", "DRUG:simvastatin"}
    # apixaban->CYP3A4->back to apixaban would reuse the same edge, so it must NOT match; other CYP3A4 substrates must
    back = q("MATCH (a {id:'DRUG:apixaban'})-[r:METABOLIZED_BY]-(b)-[s:METABOLIZED_BY]-(c) RETURN c")
    ids = {r["c"]["id"] for r in back["rows"]}
    assert "DRUG:apixaban" not in ids and {"DRUG:simvastatin", "DRUG:atorvastatin"} <= ids
    assert q("MATCH (a)-[r]-(b) RETURN count(*)")["rows"][0]["count"] > 20
    assert q("MATCH (a {id:'DRUG:nonexistent'}) RETURN a")["row_count"] == 0


def test_gremlin_semantics(svc):
    service, _ = svc
    q = lambda s: service.run_graph_query(s, "HOSP_A", 200)
    ids = lambda r: {n["id"] for n in r["rows"]}
    assert ids(q("g.V('DRUG:fluconazole').out('INHIBITS_ENZYME')")) == {"ENZYME:cyp3a4", "ENZYME:cyp2c9"}
    assert "DRUG:apixaban" in ids(q("g.V('DRUG:fluconazole').out('INHIBITS_ENZYME').in('METABOLIZED_BY')"))
    assert q("g.V('DRUG:fluconazole').out('INHIBITS_ENZYME').in('METABOLIZED_BY').dedup().count()")["rows"][0]["count"] == \
        len(ids(q("g.V('DRUG:fluconazole').out('INHIBITS_ENZYME').in('METABOLIZED_BY')")))
    assert ids(q("g.V().hasLabel('Enzyme')")) <= {"ENZYME:cyp3a4", "ENZYME:cyp2c9", "ENZYME:cyp2c19", "ENZYME:cyp2d6"}
    assert ids(q("g.V().has('name','Eliquis')")) == {"DRUG:apixaban"}
    assert q("g.V('DRUG:apixaban').both().values('name')")["rows"]
    assert q("g.V('DRUG:apixaban').out('METABOLIZED_BY').limit(1)")["row_count"] == 1


def test_k_hop_over_adjacency_matches_graphstore(seeded_dir, svc):
    """The Cosmos-adjacency BFS must agree with the in-memory GraphStore for every hop count."""
    service, store = svc
    from src.pipelines.index.persistence import IndexPersistence as P
    state = P(store, LocalBlobStore(seeded_dir / "blob"), SETTINGS).load(["HOSP_A"])
    for seeds in (["DRUG:fluconazole"], ["DRUG:warfarin", "DRUG:apixaban"], ["CONDITION:chronic_kidney_disease"]):
        for hops in (1, 2, 3):
            mem = state.graph.k_hop("HOSP_A", seeds, hops)
            depth, edges = AdjacencyAccess(service.docs, "HOSP_A").k_hop(seeds, hops)
            assert depth == mem.node_hops, (seeds, hops)
            assert {e["edge_id"]: e["hop"] for e in edges.values()} == {h.edge.edge_id: h.hop for h in mem.edges}
    with pytest.raises(ValueError):
        AdjacencyAccess(service.docs, "HOSP_A").k_hop(["DRUG:warfarin"], 4)


def test_get_subgraph_validation_and_pruning(svc):
    service, _ = svc
    full = service.get_subgraph(["DRUG:fluconazole"], "HOSP_A", 3, 100)
    pruned = service.get_subgraph(["DRUG:fluconazole"], "HOSP_A", 3, 5)
    assert pruned["returned_edges"] == 5 and pruned["total_candidate_edges"] == full["total_candidate_edges"]
    assert [e["edge_id"] for e in pruned["edges"]] == [e["edge_id"] for e in full["edges"][:5]]  # best-first
    assert service.get_subgraph(["no such entity xyz"], "HOSP_A")["missing_seeds"] == ["no such entity xyz"]
    for bad in (dict(max_hops=0), dict(max_hops=4), dict(top_k=0), dict(top_k=101)):
        with pytest.raises(ValueError):
            service.get_subgraph(["DRUG:warfarin"], "HOSP_A", **{"max_hops": 2, "top_k": 15, **bad})
    with pytest.raises(ValueError):
        service.get_subgraph([], "HOSP_A")
