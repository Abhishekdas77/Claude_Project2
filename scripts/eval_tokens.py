"""Prompt-token reduction on the golden set: naive RAG vs the optimized graph pipeline.

    python -m scripts.eval_tokens [--embedding hash|bge] [--tune] [--out data/eval/token_report.json]

Naive baseline = CO-STAR system prompt + question + the full top-N dense chunks (N = naive_baseline_chunks, default 5).
Optimized      = tokens actually sent by the LangGraph workflow (pruned subgraph + re-ranked chunks, summed over verify retries).
Reported per configuration (tiktoken, exact):
  cold  - empty cache: pure pruning effect (the number the >=40% target is judged on)
  warm  - second pass over the same questions: repeated traffic served by the semantic cache (0 prompt tokens per hit)
plus a quality guard so reduction can't come from dropping evidence: gold-chunk recall in the prompt (vs the naive prompt)
and the share of questions whose answer verifies (faithfulness >= 0.95).
--tune grid-searches top_k_edges x max_context_chunks and picks the cheapest config that does not lose recall or verified rate.
Queries that never reach the LLM (refused / no entity / no evidence) have no prompt to compare and are excluded (counted).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_synthetic_data import build_corpus  # noqa: E402
from src.config import Settings  # noqa: E402
from src.graph.services import Services  # noqa: E402
from src.graph.workflow import compile_graph, run_query  # noqa: E402
from src.optimization.token_ledger import TokenLedger, naive_context  # noqa: E402
from src.pipelines.index import HybridRetriever, build_index  # noqa: E402
from src.pipelines.index.embedder import get_embedder  # noqa: E402
from src.pipelines.ingest import load_bytes  # noqa: E402
from src.pipelines.ingest.tokens import count_tokens, reduction_pct  # noqa: E402

TARGET_PCT = 40.0
GOLDEN = ROOT / "data" / "eval" / "golden_set.json"


def build_retriever(base: Settings) -> HybridRetriever:
    docs: dict = {}
    for name, (_, data) in sorted(build_corpus().items()):
        t = name.split("/")[0]
        docs.setdefault(t, []).append(load_bytes(data, name.split("/")[-1], t))
    emb = get_embedder(base)
    state, _ = build_index(docs, base, embedder=emb)
    return HybridRetriever(state, emb, settings=base)


def recall(gold: list[str], got: list[str]) -> float:
    return len(set(gold) & set(got)) / len(gold) if gold else 1.0


async def run_config(retriever: HybridRetriever, settings: Settings, items: list[dict]) -> dict:
    retriever.settings = settings
    sv = Services.build(retriever, settings)
    graph = compile_graph(sv)
    out: dict = {"config": {k: getattr(settings, k) for k in ("top_k_edges", "max_context_chunks", "context_token_budget",
                                                              "naive_baseline_chunks", "cache_threshold", "max_hops")}}
    base_rec = [recall(it["gold_chunk_ids"], [c for c, _ in retriever.dense_chunks(it["tenant_id"], it["question"], settings.naive_baseline_chunks)])
                for it in items]
    for name in ("cold", "warm"):
        sv.ledger = TokenLedger(window=len(items))
        ctx_b = ctx_o = verified = excluded = 0
        rec, per_q = [], []
        for it in items:
            st = await run_query(sv, it["question"], it["tenant_id"], graph=graph)
            m = st["metrics"]
            if "prompt_tokens_baseline" not in m:
                excluded += 1
                continue
            rec.append(recall(it["gold_chunk_ids"], [c["chunk_id"] for c in (st.get("subgraph") or {}).get("chunks", [])]))
            verified += st["status"] in ("verified", "cached")
            if not st.get("cache_hit"):
                ctx_b += count_tokens(naive_context(retriever, it["tenant_id"], it["question"], settings.naive_baseline_chunks))
                ctx_o += count_tokens(st.get("context", ""))
            per_q.append(m["token_reduction_pct"])
        snap = sv.ledger.snapshot()
        n = snap["queries"]
        out[name] = {"queries": n, "excluded_no_llm_call": excluded,
                     "prompt_reduction_pct": snap["cumulative_reduction_pct"], "mean_per_query_pct": round(mean(per_q), 2) if per_q else 0.0,
                     "rolling_avg_pct": snap["rolling_avg_pct"], "baseline_tokens": snap["baseline_tokens"],
                     "optimized_tokens": snap["optimized_tokens"], "cache_hits": snap["cache_hits"],
                     "context_only_reduction_pct": reduction_pct(ctx_b, ctx_o) if ctx_b else None,
                     "gold_chunk_recall_in_prompt": round(mean(rec), 4) if rec else 0.0, "verified_rate": round(verified / n, 4) if n else 0.0}
        if name == "warm":
            out["cache"] = {t: sv.cache.stats(t) for t in sorted({it["tenant_id"] for it in items})}
    out["naive_gold_chunk_recall"] = round(mean(base_rec), 4)
    return out


def show(r: dict) -> None:
    c, w = r["cold"], r["warm"]
    print(f"config {r['config']}")
    print(f"  naive top-{r['config']['naive_baseline_chunks']} gold-chunk recall {r['naive_gold_chunk_recall']:.3f}")
    print(f"  COLD (pruning only): {c['baseline_tokens']} -> {c['optimized_tokens']} prompt tokens = {c['prompt_reduction_pct']}% "
          f"(mean/query {c['mean_per_query_pct']}%; context-only {c['context_only_reduction_pct']}%) "
          f"recall {c['gold_chunk_recall_in_prompt']:.3f} verified {c['verified_rate']:.3f}  [{c['queries']} queries, {c['excluded_no_llm_call']} without LLM call]")
    print(f"  WARM (repeat traffic): {w['prompt_reduction_pct']}% ({w['cache_hits']}/{w['queries']} cache hits)")


async def amain(a: argparse.Namespace) -> dict:
    base = Settings(_env_file=None, embedding_mode=a.embedding)
    items = json.loads(GOLDEN.read_text())["items"]
    retriever = build_retriever(base)
    report: dict = {"embedding": a.embedding, "target_pct": TARGET_PCT}
    default = await run_config(retriever, base, items)
    report["default"] = default
    show(default)
    if a.tune:
        grid = []
        for k in (3, 5, 8, 15):
            for ch in (0, 1, 2, 3, 4):
                r = await run_config(retriever, Settings(_env_file=None, embedding_mode=a.embedding, top_k_edges=k, max_context_chunks=ch), items)
                grid.append(r)
        report["grid"] = [{**g["config"], **{f"cold_{x}": g["cold"][x] for x in ("prompt_reduction_pct", "gold_chunk_recall_in_prompt", "verified_rate")}} for g in grid]
        print("\n top_k chunks | cold_reduction% recall verified")
        for g in report["grid"]:
            print(f" {g['top_k_edges']:>5} {g['max_context_chunks']:>6} | {g['cold_prompt_reduction_pct']:>8} {g['cold_gold_chunk_recall_in_prompt']:>9.3f} {g['cold_verified_rate']:>8.3f}")
        # no-regression guard: recall >= the default config's, verified rate >= the default's
        ok = [g for g in grid if g["cold"]["gold_chunk_recall_in_prompt"] >= default["cold"]["gold_chunk_recall_in_prompt"] - 1e-9
              and g["cold"]["verified_rate"] >= default["cold"]["verified_rate"] - 1e-9]
        best = max(ok or grid, key=lambda g: g["cold"]["prompt_reduction_pct"])
        report["recommended"] = {**best["config"], "guard_satisfied": bool(ok)}
        print("\nrecommended (cheapest config with no recall / verified-rate loss):")
        show(best)
    report["target_met_cold_default"] = default["cold"]["prompt_reduction_pct"] >= TARGET_PCT
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--embedding", choices=("hash", "bge"), default="hash")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data" / "eval" / "token_report.json"))
    r = asyncio.run(amain(ap.parse_args()))
    print(f"\ntarget >= {TARGET_PCT}% (cold, default config): {'MET' if r['target_met_cold_default'] else 'NOT MET'}")


if __name__ == "__main__":
    main()
