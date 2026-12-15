"""Codebase graph index: docs/codegraph.json + docs/codegraph.mmd (Mermaid module-dependency diagram).

    python -m scripts.codegraph [--roots src scripts tests] [--out docs]      # or: make codegraph

Pure-stdlib AST map (Graphify was not used: it is not a dependency of this project and nothing here needs it).
For every .py file: package, one-line docstring, LOC, classes (with methods), top-level functions with signatures and
line numbers, internal imports (resolved to module paths, relative imports included) and third-party imports.
Edges = internal module -> internal module imports. The Mermaid diagram covers non-test code, grouped by package.
Future sessions: read docs/codegraph.json first, then open only the lines you need.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"__pycache__", ".venv", "venv", "node_modules", ".git", "data", ".pytest_cache"}
STDLIB = set(sys.stdlib_module_names)


def module_name(path: Path) -> str:
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def sig(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args = ast.unparse(fn.args)
        ret = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    except Exception:  # pragma: no cover
        args, ret = "...", ""
    return f"{'async ' if isinstance(fn, ast.AsyncFunctionDef) else ''}def {fn.name}({args}){ret}"


def first_line(doc: str | None) -> str:
    return (doc or "").strip().splitlines()[0][:160] if doc and doc.strip() else ""


def resolve_import(node: ast.AST, current: str, is_pkg: bool, known: set[str]) -> list[str]:
    """Internal module names referenced by an import node (empty for third-party/stdlib)."""
    out: list[str] = []
    if isinstance(node, ast.Import):
        for a in node.names:
            out.append(a.name)
    elif isinstance(node, ast.ImportFrom):
        if node.level:
            base = current.split(".")
            base = base if is_pkg else base[:-1]
            base = base[: len(base) - (node.level - 1)]
            mod = ".".join(base + ([node.module] if node.module else []))
        else:
            mod = node.module or ""
        subs = [f"{mod}.{a.name}" for a in node.names if f"{mod}.{a.name}" in known]   # `from pkg import submodule`
        if len(subs) != len(node.names):                # some names are plain objects from `mod` itself
            out.append(mod)
        out += subs
    found = []
    for m in out:
        while m and m not in known:
            m = m.rpartition(".")[0]
        if m:
            found.append(m)
    return list(dict.fromkeys(found))


def analyse(path: Path, known: set[str]) -> dict:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    mod, is_pkg = module_name(path), path.name == "__init__.py"
    internal: list[str] = []
    external: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            hits = resolve_import(n, mod, is_pkg, known)
            internal += [h for h in hits if h != mod]
            if not hits:
                top = (n.names[0].name if isinstance(n, ast.Import) else (n.module or "")).split(".")[0]
                if top and not (isinstance(n, ast.ImportFrom) and n.level) and top not in STDLIB and top != "__future__":
                    external.add(top)
    classes, functions = [], []
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            classes.append({"name": n.name, "line": n.lineno, "doc": first_line(ast.get_docstring(n)),
                            "bases": [ast.unparse(b) for b in n.bases],
                            "methods": [{"name": m.name, "line": m.lineno} for m in n.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                                        and not m.name.startswith("__")]})
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append({"name": n.name, "line": n.lineno, "signature": sig(n), "doc": first_line(ast.get_docstring(n))})
    kind = "test" if path.parts[len(ROOT.parts)] == "tests" else "script" if path.parts[len(ROOT.parts)] == "scripts" else "src"
    if kind == "test":  # tests: names only (keeps the index small)
        classes = [{"name": c["name"], "line": c["line"]} for c in classes]
        functions = [{"name": f["name"], "line": f["line"]} for f in functions if f["name"].startswith("test_")]
    return {"module": mod, "path": str(path.relative_to(ROOT)), "package": mod.rpartition(".")[0] or mod,
            "kind": kind,
            "doc": first_line(ast.get_docstring(tree)), "loc": src.count("\n") + 1, "imports": sorted(set(internal)),
            "external": sorted(external), "classes": classes, "functions": functions}


def collect(roots: list[str]) -> list[Path]:
    files = []
    for r in roots:
        for p in sorted((ROOT / r).rglob("*.py")):
            if not SKIP_DIRS & set(p.relative_to(ROOT).parts):
                files.append(p)
    return files


def build(roots: list[str]) -> dict:
    files = collect(roots)
    known = {module_name(p) for p in files}
    mods = [analyse(p, known) for p in files]
    edges = sorted({(m["module"], i) for m in mods for i in m["imports"]})
    imported_by: dict[str, list[str]] = {}
    for a, b in edges:
        imported_by.setdefault(b, []).append(a)
    for m in mods:
        m["imported_by"] = sorted(imported_by.get(m["module"], []))
    return {"generated_by": "scripts/codegraph.py (ast)", "roots": roots, "modules": mods,
            "edges": [{"from": a, "to": b} for a, b in edges],
            "summary": {"modules": len(mods), "edges": len(edges), "loc": sum(m["loc"] for m in mods)}}


def mermaid(graph: dict) -> str:
    mods = [m for m in graph["modules"] if m["kind"] != "test" and not m["module"].endswith("__init__")]
    keep = {m["module"] for m in mods}
    ident = lambda s: re.sub(r"\W", "_", s)  # noqa: E731
    lines = ["flowchart LR"]
    by_pkg: dict[str, list[dict]] = {}
    for m in mods:
        by_pkg.setdefault(m["package"], []).append(m)
    for pkg, ms in sorted(by_pkg.items()):
        lines.append(f'  subgraph {ident(pkg)}["{pkg}"]')
        lines += [f'    {ident(m["module"])}["{m["module"].rpartition(".")[2] or m["module"]}"]' for m in ms]
        lines.append("  end")
    for e in graph["edges"]:
        if e["from"] in keep and e["to"] in keep:
            lines.append(f'  {ident(e["from"])} --> {ident(e["to"])}')
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--roots", nargs="+", default=["src", "scripts", "tests"])
    ap.add_argument("--out", default=str(ROOT / "docs"))
    a = ap.parse_args()
    g = build(a.roots)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "codegraph.json").write_text(json.dumps(g, separators=(",", ":")) + "\n")
    (out / "codegraph.mmd").write_text(mermaid(g))
    print(f"codegraph: {g['summary']['modules']} modules, {g['summary']['edges']} edges, {g['summary']['loc']} LOC -> {out}/codegraph.json, codegraph.mmd")


if __name__ == "__main__":
    main()
