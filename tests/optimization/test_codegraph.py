import json

from scripts.codegraph import ROOT, build, mermaid, resolve_import
import ast


def test_codegraph_resolves_internal_imports_and_renders_mermaid():
    g = build(["src", "scripts"])
    mods = {m["module"]: m for m in g["modules"]}
    assert {"src.optimization.pruning", "src.graph.nodes"} <= set(mods)
    assert "src.optimization.pruning" in mods["src.graph.nodes"]["imports"]
    assert "src.graph.nodes" in mods["src.optimization.pruning"]["imported_by"]
    assert "numpy" in mods["src.optimization.semantic_cache"]["external"] and "json" not in mods["src.optimization.semantic_cache"]["external"]
    assert any(f["name"] == "prune_subgraph" and f["line"] > 0 for f in mods["src.optimization.pruning"]["functions"])
    assert {"from": "src.graph.nodes", "to": "src.optimization.pruning"} in g["edges"]
    mm = mermaid(g)
    assert mm.startswith("flowchart LR") and "src_graph_nodes --> src_optimization_pruning" in mm
    json.dumps(g)


def test_relative_import_resolution():
    known = {"pkg", "pkg.a", "pkg.b"}
    node = ast.parse("from . import b").body[0]
    assert resolve_import(node, "pkg.a", False, known) == ["pkg.b"]
    node = ast.parse("from .b import X").body[0]
    assert resolve_import(node, "pkg", True, known) == ["pkg.b"]
    assert (ROOT / "scripts" / "codegraph.py").exists()
