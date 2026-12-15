"""Read-only graph access over the Cosmos adjacency store + a safe Cypher/Gremlin-like query subset.

Nothing here evals or forwards query text to a database: queries are tokenised, parsed into a small
plan, and executed with point reads / tenant-partition scans on `graph_nodes` (node docs carry their
adjacency lists). Anything outside the subset (and every mutating keyword) is rejected.

Cypher subset:
  MATCH (a:Drug {name:'Coumadin'})-[r:INTERACTS_WITH|INHIBITS_ENZYME]->(b)<-[:METABOLIZED_BY]-(c)
  [WHERE r.weight >= 0.7 AND c.type = 'Drug'] RETURN a, r, c [LIMIT 20]      (or RETURN count(*))
  up to 3 relationships; directions -[]->, <-[]-, -[]-
Gremlin subset:
  g.V('DRUG:warfarin').out('INTERACTS_WITH').in('METABOLIZED_BY').has('type','Drug').dedup().limit(10)
  steps: V has hasLabel out in both limit dedup count values
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from src.pipelines.index.graph_store import MAX_HOPS_LIMIT
from src.storage.cosmos import DocumentStore

MAX_STEPS = 3
MAX_LIMIT = 200
DEFAULT_LIMIT = 50
MAX_ROWS = 5000
MAX_QUERY_LEN = 500
HOP_DECAY = 0.7
NODE_PROPS = {"id", "name", "type", "description"}
EDGE_PROPS = {"weight", "relation", "edge_id"}
FORBIDDEN = {"create", "delete", "detach", "set", "merge", "remove", "drop", "call", "load", "foreach", "unwind",
             "addv", "adde", "property", "sideeffect", "system", "with", "union", "optional"}


class QueryError(ValueError):
    pass


# ---------------------------------------------------------------------------- access layer
class AdjacencyAccess:
    """Tenant-scoped, read-only view of the persisted graph. Memoises reads for one request."""

    def __init__(self, docs: DocumentStore, tenant_id: str) -> None:
        if not tenant_id:
            raise ValueError("tenant_id is required")
        self.docs, self.tenant = docs, tenant_id
        self._nodes: dict[str, dict[str, Any] | None] = {}
        self._edges: dict[str, dict[str, Any] | None] = {}
        self._all: list[dict[str, Any]] | None = None
        self.reads = 0

    def node(self, node_id: str) -> dict[str, Any] | None:
        if node_id not in self._nodes:
            self.reads += 1
            d = self.docs.get("graph_nodes", node_id, self.tenant)
            self._nodes[node_id] = d if d and d.get("doc_type") == "node" and d.get("hospital_tenant_id") == self.tenant else None
        return self._nodes[node_id]

    def edge(self, edge_id: str) -> dict[str, Any] | None:
        if edge_id not in self._edges:
            self.reads += 1
            d = self.docs.get("graph_edges", edge_id, self.tenant)
            self._edges[edge_id] = d if d and d.get("hospital_tenant_id") == self.tenant else None
        return self._edges[edge_id]

    def all_nodes(self) -> list[dict[str, Any]]:
        if self._all is None:
            self._all = sorted(self.docs.query("graph_nodes", self.tenant, {"doc_type": "node"}), key=lambda d: d["id"])
            for d in self._all:
                self._nodes.setdefault(d["id"], d)
        return self._all

    def adjacent(self, node_id: str, direction: str = "both", rels: Iterable[str] | None = None) -> list[dict[str, Any]]:
        """Normalised incident edges: {edge_id, relation, weight, head, tail, neighbor}."""
        n = self.node(node_id)
        if not n:
            return []
        rel = {r.upper() for r in rels} if rels else None
        out: list[dict[str, Any]] = []
        for side in ("out", "in"):
            if direction not in (side, "both"):
                continue
            for a in n.get("adjacency", {}).get(side, []):
                if rel and a["relation"].upper() not in rel:
                    continue
                head, tail = (node_id, a["target"]) if side == "out" else (a["target"], node_id)
                out.append({"edge_id": a["edge_id"], "relation": a["relation"], "weight": a["weight"],
                            "head": head, "tail": tail, "neighbor": a["target"]})
        out.sort(key=lambda e: (-e["weight"], e["edge_id"]))
        return out

    def k_hop(self, seeds: list[str], max_hops: int) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
        """Same semantics as GraphStore.k_hop: every node at depth < max_hops is expanded; edge hop = depth+1."""
        if not 1 <= max_hops <= MAX_HOPS_LIMIT:
            raise ValueError(f"max_hops must be between 1 and {MAX_HOPS_LIMIT}")
        depth = {s: 0 for s in dict.fromkeys(seeds) if self.node(s)}
        frontier, found = list(depth), {}
        for d in range(max_hops):
            nxt = []
            for nid in frontier:
                for e in self.adjacent(nid):
                    found.setdefault(e["edge_id"], {**e, "hop": d + 1})
                    if e["neighbor"] not in depth and self.node(e["neighbor"]):
                        depth[e["neighbor"]] = d + 1
                        nxt.append(e["neighbor"])
            frontier = nxt
        return depth, found


# ---------------------------------------------------------------------------- tokenizer
TOKEN_RE = re.compile(
    r"""\s*(?:(?P<str>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")|(?P<num>\d+(?:\.\d+)?)|(?P<op><>|!=|>=|<=|=|>|<)"""
    r"""|(?P<id>[A-Za-z_][A-Za-z0-9_]*)|(?P<sym>[()\[\]{}:,.|*\-]))"""
)


@dataclass
class Tok:
    kind: str  # str num op id sym
    val: Any


def tokenize(q: str) -> list[Tok]:
    if not isinstance(q, str) or not q.strip():
        raise QueryError("query must be a non-empty string")
    if len(q) > MAX_QUERY_LEN:
        raise QueryError(f"query exceeds {MAX_QUERY_LEN} characters")
    toks, pos = [], 0
    while pos < len(q):
        if q[pos:].strip() == "":
            break
        m = TOKEN_RE.match(q, pos)
        if not m or m.end() == pos:
            raise QueryError(f"unsupported syntax near {q[pos:pos + 15]!r}")
        pos = m.end()
        k = m.lastgroup or ""
        v = m.group(k)
        if k == "str":
            v = re.sub(r"\\(.)", r"\1", v[1:-1])
        elif k == "num":
            v = float(v) if "." in v else int(v)
        elif k == "id" and v.lower() in FORBIDDEN:
            raise QueryError(f"'{v}' is not allowed: this endpoint is read-only and supports a restricted query subset")
        toks.append(Tok(k, v))
    return toks


class Stream:
    def __init__(self, toks: list[Tok]) -> None:
        self.t, self.i = toks, 0

    def peek(self, off: int = 0) -> Tok | None:
        return self.t[self.i + off] if self.i + off < len(self.t) else None

    def next(self) -> Tok:
        if self.i >= len(self.t):
            raise QueryError("unexpected end of query")
        self.i += 1
        return self.t[self.i - 1]

    def sym(self, s: str) -> bool:
        t = self.peek()
        return bool(t and t.kind == "sym" and t.val == s)

    def expect_sym(self, s: str) -> None:
        t = self.next()
        if not (t.kind == "sym" and t.val == s):
            raise QueryError(f"expected '{s}' but found {t.val!r}")

    def kw(self, word: str) -> bool:
        t = self.peek()
        return bool(t and t.kind == "id" and t.val.upper() == word)

    def expect_kw(self, word: str) -> None:
        t = self.next()
        if not (t.kind == "id" and t.val.upper() == word):
            raise QueryError(f"expected {word} but found {t.val!r}")

    def ident(self) -> str:
        t = self.next()
        if t.kind != "id":
            raise QueryError(f"expected identifier but found {t.val!r}")
        return t.val

    def literal(self) -> Any:
        t = self.next()
        if t.kind in ("str", "num"):
            return t.val
        raise QueryError(f"expected a string or number literal but found {t.val!r}")

    @property
    def done(self) -> bool:
        return self.i >= len(self.t)


# ---------------------------------------------------------------------------- plan + cypher parser
@dataclass
class NodePat:
    var: str | None = None
    label: str | None = None
    props: dict[str, Any] = field(default_factory=dict)


@dataclass
class RelPat:
    var: str | None
    rels: list[str]
    direction: str  # out | in | both
    node: NodePat


@dataclass
class Cond:
    var: str
    prop: str
    op: str
    value: Any


@dataclass
class CypherPlan:
    start: NodePat
    steps: list[RelPat]
    conds: list[Cond]
    returns: list[str]
    count: bool
    limit: int


def _parse_node(s: Stream) -> NodePat:
    s.expect_sym("(")
    n = NodePat()
    t = s.peek()
    if t and t.kind == "id":
        n.var = s.ident()
    if s.sym(":"):
        s.next()
        n.label = s.ident()
    if s.sym("{"):
        s.next()
        while True:
            k = s.ident()
            if k not in NODE_PROPS - {"description"}:
                raise QueryError(f"unsupported node property filter {k!r}; allowed: id, name, type")
            s.expect_sym(":")
            n.props[k] = s.literal()
            if s.sym(","):
                s.next()
                continue
            break
        s.expect_sym("}")
    s.expect_sym(")")
    return n


def _parse_rel(s: Stream) -> tuple[str | None, list[str], str]:
    left_arrow = False
    if s.peek() and s.peek().kind == "op" and s.peek().val == "<":  # type: ignore[union-attr]
        s.next()
        left_arrow = True
    s.expect_sym("-")
    s.expect_sym("[")
    var, rels = None, []
    if s.peek() and s.peek().kind == "id":  # type: ignore[union-attr]
        var = s.ident()
    if s.sym(":"):
        s.next()
        rels.append(s.ident().upper())
        while s.sym("|"):
            s.next()
            rels.append(s.ident().upper())
    s.expect_sym("]")
    s.expect_sym("-")
    right_arrow = False
    if s.peek() and s.peek().kind == "op" and s.peek().val == ">":  # type: ignore[union-attr]
        s.next()
        right_arrow = True
    if left_arrow and right_arrow:
        raise QueryError("relationship cannot point both ways")
    return var, rels, "in" if left_arrow else "out" if right_arrow else "both"


def parse_cypher(q: str) -> CypherPlan:
    s = Stream(tokenize(q))
    s.expect_kw("MATCH")
    start = _parse_node(s)
    steps: list[RelPat] = []
    while s.sym("-") or (s.peek() and s.peek().kind == "op" and s.peek().val == "<"):  # type: ignore[union-attr]
        if len(steps) >= MAX_STEPS:
            raise QueryError(f"at most {MAX_STEPS} relationships per pattern")
        var, rels, direction = _parse_rel(s)
        steps.append(RelPat(var, rels, direction, _parse_node(s)))
    conds: list[Cond] = []
    if s.kw("WHERE"):
        s.next()
        while True:
            var = s.ident()
            s.expect_sym(".")
            prop = s.ident()
            op = s.next()
            if op.kind != "op":
                raise QueryError("expected a comparison operator in WHERE")
            conds.append(Cond(var, prop, "<>" if op.val == "!=" else op.val, s.literal()))
            if s.kw("AND"):
                s.next()
                continue
            break
    s.expect_kw("RETURN")
    returns, count = [], False
    if s.kw("COUNT"):
        s.next(); s.expect_sym("("); s.expect_sym("*"); s.expect_sym(")")
        count = True
    else:
        returns.append(s.ident())
        while s.sym(","):
            s.next()
            returns.append(s.ident())
    limit = DEFAULT_LIMIT
    if s.kw("LIMIT"):
        s.next()
        limit = s.literal()
        if not isinstance(limit, int) or limit < 1:
            raise QueryError("LIMIT must be a positive integer")
    if not s.done:
        raise QueryError(f"unexpected trailing input {s.peek().val!r}")  # type: ignore[union-attr]
    plan = CypherPlan(start, steps, conds, returns, count, min(limit, MAX_LIMIT))
    _validate_plan(plan)
    return plan


def _validate_plan(p: CypherPlan) -> None:
    node_vars = {n.var for n in [p.start, *[st.node for st in p.steps]] if n.var}
    edge_vars = {st.var for st in p.steps if st.var}
    if len(node_vars | edge_vars) != len([v for v in [p.start.var, *[x for st in p.steps for x in (st.var, st.node.var)]] if v]):
        raise QueryError("variable names must be unique")
    known = node_vars | edge_vars
    for r in p.returns:
        if r not in known:
            raise QueryError(f"RETURN references unknown variable {r!r}")
    for c in p.conds:
        if c.var not in known:
            raise QueryError(f"WHERE references unknown variable {c.var!r}")
        allowed = EDGE_PROPS if c.var in edge_vars else NODE_PROPS
        if c.prop not in allowed:
            raise QueryError(f"unsupported property {c.var}.{c.prop}; allowed: {sorted(allowed)}")
        if c.op not in ("=", "<>", ">", "<", ">=", "<="):
            raise QueryError(f"unsupported operator {c.op}")


# ---------------------------------------------------------------------------- execution (cypher)
def _name_match(doc: dict[str, Any], want: str) -> bool:
    w = want.casefold()
    return doc.get("name", "").casefold() == w or any(a.casefold() == w for a in doc.get("aliases", []))


def _node_ok(doc: dict[str, Any], pat: NodePat) -> bool:
    if pat.label and doc.get("type", "").casefold() != pat.label.casefold():
        return False
    for k, v in pat.props.items():
        if k == "id" and doc["id"] != v:
            return False
        if k == "name" and not _name_match(doc, str(v)):
            return False
        if k == "type" and doc.get("type", "").casefold() != str(v).casefold():
            return False
    return True


def _cmp(a: Any, op: str, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        a, b = a.casefold(), b.casefold()
    try:
        return {"=": a == b, "<>": a != b, ">": a > b, "<": a < b, ">=": a >= b, "<=": a <= b}[op]
    except TypeError:
        return False


def _cond_ok(b: dict[str, Any], c: Cond) -> bool:
    obj = b[c.var]
    if obj["kind"] == "node":
        d = obj["doc"]
        val = d["id"] if c.prop == "id" else d.get(c.prop, "")
    else:
        val = obj["edge"].get(c.prop)
    return _cmp(val, c.op, c.value)


def render_node(d: dict[str, Any]) -> dict[str, Any]:
    return {"id": d["id"], "type": d.get("type"), "name": d.get("name"), "description": d.get("description", ""),
            "chunk_ids": d.get("chunk_ids", [])}


def render_edge(e: dict[str, Any], acc: AdjacencyAccess) -> dict[str, Any]:
    full = acc.edge(e["edge_id"]) or {}
    return {"edge_id": e["edge_id"], "relation": e["relation"], "head": e["head"], "tail": e["tail"],
            "weight": e["weight"], "provenance": full.get("provenance", [])}


def exec_cypher(acc: AdjacencyAccess, plan: CypherPlan) -> dict[str, Any]:
    if "id" in plan.start.props:
        d = acc.node(plan.start.props["id"])
        starts = [d] if d and _node_ok(d, plan.start) else []
    else:
        starts = [d for d in acc.all_nodes() if _node_ok(d, plan.start)]
    rows = [{"nodes": [d], "edges": [], "b": ({plan.start.var: {"kind": "node", "doc": d}} if plan.start.var else {})} for d in starts]
    truncated = False
    for st in plan.steps:
        nxt = []
        for r in rows:
            cur = r["nodes"][-1]
            for e in acc.adjacent(cur["id"], st.direction, st.rels):
                if any(e["edge_id"] == x["edge_id"] for x in r["edges"]):
                    continue  # relationship uniqueness within a path
                nd = acc.node(e["neighbor"])
                if not nd or not _node_ok(nd, st.node):
                    continue
                b = dict(r["b"])
                if st.var:
                    b[st.var] = {"kind": "edge", "edge": e}
                if st.node.var:
                    b[st.node.var] = {"kind": "node", "doc": nd}
                nxt.append({"nodes": [*r["nodes"], nd], "edges": [*r["edges"], e], "b": b})
                if len(nxt) >= MAX_ROWS:
                    truncated = True
                    break
            if truncated:
                break
        rows = nxt
    rows = [r for r in rows if all(_cond_ok(r["b"], c) for c in plan.conds)]
    if plan.count:
        return {"columns": ["count"], "rows": [{"count": len(rows)}], "row_count": 1, "truncated": truncated}
    out = []
    for r in rows[: plan.limit]:
        out.append({v: (render_node(r["b"][v]["doc"]) if r["b"][v]["kind"] == "node" else render_edge(r["b"][v]["edge"], acc))
                    for v in plan.returns})
    return {"columns": plan.returns, "rows": out, "row_count": len(out), "truncated": truncated or len(rows) > plan.limit}


# ---------------------------------------------------------------------------- gremlin
@dataclass
class GremlinPlan:
    start_ids: list[str]
    ops: list[tuple[str, list[Any]]]


def parse_gremlin(q: str) -> GremlinPlan:
    s = Stream(tokenize(q))
    if s.ident() != "g":
        raise QueryError("gremlin queries must start with g.V(...)")
    s.expect_sym(".")
    if s.ident() != "V":
        raise QueryError("only g.V(...) traversals are supported")
    start = _gargs(s)
    ops: list[tuple[str, list[Any]]] = []
    hops = 0
    while s.sym("."):
        s.next()
        name = s.ident()
        args = _gargs(s)
        if name in ("out", "in", "both"):
            hops += 1
            if hops > MAX_STEPS:
                raise QueryError(f"at most {MAX_STEPS} traversal steps")
            if not all(isinstance(a, str) for a in args):
                raise QueryError(f"{name}() takes relation names")
        elif name == "has":
            if len(args) != 2 or args[0] not in NODE_PROPS - {"description"}:
                raise QueryError("has(key, value) supports keys id, name, type")
        elif name == "hasLabel":
            if not args:
                raise QueryError("hasLabel needs a label")
        elif name == "limit":
            if len(args) != 1 or not isinstance(args[0], int) or args[0] < 1:
                raise QueryError("limit(n) needs a positive integer")
        elif name == "values":
            if len(args) != 1 or args[0] not in NODE_PROPS:
                raise QueryError("values(key) supports id, name, type, description")
        elif name in ("dedup", "count"):
            if args:
                raise QueryError(f"{name}() takes no arguments")
        else:
            raise QueryError(f"unsupported step {name!r}")
        ops.append((name, args))
    if not s.done:
        raise QueryError(f"unexpected trailing input {s.peek().val!r}")  # type: ignore[union-attr]
    if any(n in ("count", "values") for n, _ in ops[:-1]):
        raise QueryError("count()/values() must be the last step")
    return GremlinPlan([a for a in start if isinstance(a, str)], ops)


def _gargs(s: Stream) -> list[Any]:
    s.expect_sym("(")
    args: list[Any] = []
    if not s.sym(")"):
        args.append(s.literal())
        while s.sym(","):
            s.next()
            args.append(s.literal())
    s.expect_sym(")")
    return args


def exec_gremlin(acc: AdjacencyAccess, plan: GremlinPlan, limit: int) -> dict[str, Any]:
    if plan.start_ids:
        cur = [acc.node(i) for i in plan.start_ids]
        cur = [d for d in cur if d]
    else:
        cur = list(acc.all_nodes())
    truncated = False
    for name, args in plan.ops:
        if name in ("out", "in", "both"):
            nxt = []
            for d in cur:
                for e in acc.adjacent(d["id"], name if name != "in" else "in", args or None):
                    nd = acc.node(e["neighbor"])
                    if nd:
                        nxt.append(nd)
                    if len(nxt) >= MAX_ROWS:
                        truncated = True
                        break
            cur = nxt
        elif name == "has":
            cur = [d for d in cur if _node_ok(d, NodePat(props={args[0]: args[1]}))]
        elif name == "hasLabel":
            labels = {str(a).casefold() for a in args}
            cur = [d for d in cur if d.get("type", "").casefold() in labels]
        elif name == "dedup":
            cur = list({d["id"]: d for d in cur}.values())
        elif name == "limit":
            cur = cur[: args[0]]
        elif name == "count":
            return {"columns": ["count"], "rows": [{"count": len(cur)}], "row_count": 1, "truncated": truncated}
        elif name == "values":
            vals = [d["id"] if args[0] == "id" else d.get(args[0], "") for d in cur[:limit]]
            return {"columns": [args[0]], "rows": vals, "row_count": len(vals), "truncated": truncated or len(cur) > limit}
    rows = [render_node(d) for d in cur[:limit]]
    return {"columns": ["node"], "rows": rows, "row_count": len(rows), "truncated": truncated or len(cur) > limit}


# ---------------------------------------------------------------------------- entry point
def run_query(acc: AdjacencyAccess, query: str, limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    if not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise QueryError(f"limit must be between 1 and {MAX_LIMIT}")
    q = query.strip() if isinstance(query, str) else query
    if isinstance(q, str) and q[:5].upper() == "MATCH":
        plan = parse_cypher(q)
        res = exec_cypher(acc, plan)
        lang = "cypher"
    elif isinstance(q, str) and q.startswith("g."):
        res = exec_gremlin(acc, parse_gremlin(q), limit)
        lang = "gremlin"
    else:
        raise QueryError("query must start with MATCH (Cypher subset) or g.V( (Gremlin subset)")
    return {"language": lang, "tenant_id": acc.tenant, **res}
