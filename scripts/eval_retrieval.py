"""Context Recall@K on data/eval/golden_set.json (graph-hybrid retriever vs dense-chunk baseline).

    python -m scripts.eval_retrieval [--k 3 5 8 10] [--out data/eval/retrieval_report.json]

Loads the index persisted by `make ingest` (Cosmos / local stand-in), so it also exercises
the persistence round-trip. Context Recall@K = |gold_chunk_ids ∩ top-K retrieved chunks| / |gold_chunk_ids|,
averaged over questions. Node recall = share of gold_node_ids present in the retrieved subgraph.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.pipelines.index import HybridRetriever, IndexPersistence, get_embedder  # noqa: E402
from src.storage.blob import get_blob_store  # noqa: E402
from src.storage.cosmos import get_document_store  # noqa: E402

LABEL = {1: "1-hop (SOP lookup)", 2: "2-hop", 3: "3-hop"}


def recall(gold: list[str], got: list[str]) -> float:
    return len(set(gold) & set(got)) / len(gold) if gold else 1.0


def evaluate(golden: dict, retriever: HybridRetriever, ks: list[int], **kw) -> dict:
    kmax = max(ks)
    rows = []
    for it in golden["items"]:
        r = retriever.retrieve(it["tenant_id"], it["question"], top_k_chunks=kmax, **kw)
        base = [c for c, _ in retriever.dense_chunks(it["tenant_id"], it["question"], kmax)]
        got = r.chunk_ids
        rows.append({
            "id": it["id"], "hop_count": it["hop_count"],
            "hybrid": {k: recall(it["gold_chunk_ids"], got[:k]) for k in ks},
            "dense": {k: recall(it["gold_chunk_ids"], base[:k]) for k in ks},
            "node_recall": recall(it["gold_node_ids"], list(r.node_ids)),
            "token_reduction_pct": r.stats["token_reduction_pct"],
            "missed": sorted(set(it["gold_chunk_ids"]) - set(got[:ks[len(ks) // 2]])),
        })

    def agg(sel):
        rs = [x for x in rows if sel(x)]
        return {"n": len(rs),
                "hybrid_recall@k": {k: round(mean(x["hybrid"][k] for x in rs), 4) for k in ks},
                "dense_recall@k": {k: round(mean(x["dense"][k] for x in rs), 4) for k in ks},
                "node_recall": round(mean(x["node_recall"] for x in rs), 4),
                "mean_token_reduction_pct": round(mean(x["token_reduction_pct"] for x in rs), 2)}
    by_hop = {LABEL[h]: agg(lambda x, h=h: x["hop_count"] == h) for h in (1, 2, 3)}
    return {"overall": agg(lambda x: True), "by_hop": by_hop, "per_item": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(ROOT / "data/eval/golden_set.json"))
    ap.add_argument("--k", type=int, nargs="+", default=[3, 5, 8, 10])
    ap.add_argument("--out", default=str(ROOT / "data/eval/retrieval_report.json"))
    ap.add_argument("--max-hops", type=int, default=None)
    ap.add_argument("--top-k-edges", type=int, default=None)
    a = ap.parse_args()
    s = get_settings()
    golden = json.loads(Path(a.golden).read_text())
    tenants = sorted({i["tenant_id"] for i in golden["items"]})
    state = IndexPersistence(get_document_store(s), get_blob_store(s), s).load(tenants)
    if not state.chunks or not any(state.chunks.values()):
        sys.exit("index is empty; run `make ingest` first")
    emb = get_embedder(s)
    if emb.name != state.embedding_model:
        sys.exit(f"embedder mismatch: index built with {state.embedding_model!r}, current {emb.name!r}")
    ks = sorted(a.k)
    res = evaluate(golden, HybridRetriever(state, emb, settings=s), ks, max_hops=a.max_hops, top_k_edges=a.top_k_edges)
    report = {"embedding_model": emb.name, "k": ks, "hyperparameters": s.hyperparameters(), **{k: res[k] for k in ("overall", "by_hop")}, "per_item": res["per_item"]}
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")

    print(f"embedding={emb.name}  items={res['overall']['n']}  hyperparameters={s.hyperparameters()}\n")
    print("Context Recall@K            " + "".join(f"{'K='+str(k):>8}" for k in ks) + "   node_recall")
    for name, d in [("OVERALL", res["overall"]), *res["by_hop"].items()]:
        for mode in ("hybrid", "dense"):
            vals = d[f"{mode}_recall@k"]
            print(f"{name:<18}{mode:>9} " + "".join(f"{vals[k]:>8.3f}" for k in ks) + (f"   {d['node_recall']:.3f}" if mode == "hybrid" else ""))
    print(f"\nmean subgraph token reduction from top-K edge pruning: {res['overall']['mean_token_reduction_pct']}%")
    print(f"report -> {a.out}")


if __name__ == "__main__":
    main()
