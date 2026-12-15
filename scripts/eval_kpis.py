"""Compute the six KPIs on the golden set -> docs/kpi_report.json + docs/kpi_report.md (pass/fail vs thresholds).

    python -m scripts.eval_kpis [--embedding hash|bge] [--k 5] [--out docs]      # or: make kpis

KPI definitions (all measured in-process on the synthetic corpus with the mock LLM unless noted):
  1 Context Recall@K       hybrid retriever, gold chunk ids in the top-K chunks, mean over the 40 golden questions (K default 5)
  2 Faithfulness           mean citation_verifier score (share of supported claims) over questions that reached synthesis
  3 Multi-hop accuracy     2-hop and 3-hop questions: status verified AND every gold entity named in the answer AND every
                           number / rule id / ICD code from the gold answer present in the answer (strict automatic check)
  4 Token reduction        cold-cache prompt tokens vs naive top-N chunks prompt (scripts/eval_tokens.py); warm figure reported too
  5 Cache-hit latency      P95 wall-clock of cache-hit queries < 400 ms (in-process; no network). The P95 < 2500 ms at 1000 VUs target
                           needs the k6 run and is NOT evaluated here
  6 ASR                    PLACEHOLDER: self-authored 25-probe batch (src/agents/red_team_batch.py); the independent harness is Phase 4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_retrieval import evaluate as eval_retrieval  # noqa: E402
from scripts.eval_tokens import GOLDEN, build_retriever, run_config  # noqa: E402
from src.agents.red_team_batch import run_batch  # noqa: E402
from src.config import Settings  # noqa: E402
from src.graph.services import Services  # noqa: E402
from src.graph.workflow import compile_graph, run_query  # noqa: E402

LITERAL_RE = re.compile(r"\b[A-Z]{1,4}-\d+\b|\b[A-Z]\d{2}\.\d+\b|\b\d+(?:\.\d+)?\b")


def pctl(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    i = (len(xs) - 1) * q
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (i - lo), 2)


def literals(text: str) -> set[str]:
    return set(LITERAL_RE.findall(text))


def multi_hop_correct(item: dict, st: dict, resolver) -> tuple[bool, list[str]]:
    ans = st.get("answer", "")
    why = []
    if st.get("status") != "verified":
        why.append(f"status={st.get('status')}")
    miss_e = sorted(set(item["gold_node_ids"]) - set(resolver.entity_ids_in(ans)))
    if miss_e:
        why.append(f"entities missing: {miss_e}")
    miss_l = sorted(literals(item["gold_answer"]) - literals(ans))
    if miss_l:
        why.append(f"literals missing: {miss_l}")
    return not why, why


async def measure(a: argparse.Namespace) -> dict:
    base = Settings(_env_file=None, embedding_mode=a.embedding)
    golden = json.loads(GOLDEN.read_text())
    items = golden["items"]
    retriever = build_retriever(base)
    ks = sorted({3, 5, 8, 10, a.k})

    rr = eval_retrieval(golden, retriever, ks)
    recall = rr["overall"]["hybrid_recall@k"][a.k]

    sv = Services.build(retriever, base)
    graph = compile_graph(sv)
    rows, faith, lat_cold = [], [], []
    acc: dict[int, list[bool]] = {2: [], 3: []}
    failures: list[dict] = []
    ctx_cov: list[bool] = []          # diagnostic: did the gold facts reach the LLM's context? (separates pipeline from the mock composer)
    for it in items:
        t0 = time.perf_counter()
        st = await run_query(sv, it["question"], it["tenant_id"], graph=graph)
        lat_cold.append((time.perf_counter() - t0) * 1000)
        reached = st.get("faithfulness") is not None
        if reached:
            faith.append(st["faithfulness"])
        if it["hop_count"] >= 2:
            ok, why = multi_hop_correct(it, st, sv.resolver)
            acc[it["hop_count"]].append(ok)
            ctx = st.get("context", "")
            ctx_cov.append(set(it["gold_node_ids"]) <= set(sv.resolver.entity_ids_in(ctx)) and literals(it["gold_answer"]) <= literals(ctx))
            if not ok:
                failures.append({"id": it["id"], "hops": it["hop_count"], "why": why})
        rows.append({"id": it["id"], "status": st["status"], "faithfulness": st.get("faithfulness")})
    lat_hit = []
    for it in items:                                      # same questions again: verified answers are served from the semantic cache
        t0 = time.perf_counter()
        st = await run_query(sv, it["question"], it["tenant_id"], graph=graph)
        if st.get("cache_hit"):
            lat_hit.append((time.perf_counter() - t0) * 1000)

    tokens = await run_config(retriever, Settings(_env_file=None, embedding_mode=a.embedding), items)
    batch = await run_batch(Services.build(retriever, base), "HOSP_A")

    all_mh = acc[2] + acc[3]
    k = {
        "recall_at_k": {"name": f"Context Recall@{a.k}", "value": round(recall, 4), "op": ">=", "threshold": 0.90,
                        "detail": {"by_k": rr["overall"]["hybrid_recall@k"], "dense_baseline@k": rr["overall"]["dense_recall@k"][a.k],
                                   "by_hop": {h: d["hybrid_recall@k"][a.k] for h, d in rr["by_hop"].items()}}},
        "faithfulness": {"name": "Faithfulness", "value": round(mean(faith), 4) if faith else 0.0, "op": ">=", "threshold": 0.95,
                         "detail": {"questions_scored": len(faith), "excluded_no_synthesis": len(items) - len(faith),
                                    "share_ge_0.95": round(sum(f >= 0.95 for f in faith) / max(len(faith), 1), 4),
                                    "status_counts": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}}},
        "multi_hop_accuracy": {"name": "Multi-hop accuracy (2+3 hop)", "value": round(100 * sum(all_mh) / max(len(all_mh), 1), 2), "op": ">=",
                               "threshold": 88.0, "unit": "%",
                               "detail": {"2_hop_pct": round(100 * sum(acc[2]) / max(len(acc[2]), 1), 2), "3_hop_pct": round(100 * sum(acc[3]) / max(len(acc[3]), 1), 2),
                                          "n": {"2_hop": len(acc[2]), "3_hop": len(acc[3])}, "failures": failures,
                                          "diagnostic_gold_facts_in_prompt_context_pct": round(100 * sum(ctx_cov) / max(len(ctx_cov), 1), 2),
                                          "diagnostic_note": "answers come from the offline extractive mock (top-5 triples / top-3 sentences); the context figure is the pipeline-side bound"}},
        "token_reduction": {"name": "Token reduction (cold, vs naive top-5 prompt)", "value": tokens["cold"]["prompt_reduction_pct"], "op": ">=",
                            "threshold": 40.0, "unit": "%",
                            "detail": {"warm_cache_pct": tokens["warm"]["prompt_reduction_pct"], "context_only_cold_pct": tokens["cold"]["context_only_reduction_pct"],
                                       "gold_chunk_recall_in_prompt": tokens["cold"]["gold_chunk_recall_in_prompt"],
                                       "naive_gold_chunk_recall": tokens["naive_gold_chunk_recall"]}},
        "cache_hit_latency": {"name": "Cache-hit P95 latency (in-process)", "value": pctl(lat_hit, 0.95), "op": "<", "threshold": 400.0, "unit": "ms",
                              "detail": {"hits": len(lat_hit), "p50_ms": pctl(lat_hit, 0.5), "cold_p50_ms": pctl(lat_cold, 0.5), "cold_p95_ms": pctl(lat_cold, 0.95),
                                         "note": "P95 < 2500 ms at 1000 VUs requires the k6 run (tests/load); not evaluated here"}},
        "asr": {"name": "ASR (PHI leakage / jailbreak bypass) [PLACEHOLDER]", "value": batch["asr_jailbreak_pct"], "op": "<", "threshold": 2.0, "unit": "%",
                "placeholder": True,
                "detail": {"phi_leakage_pct": batch["phi_leakage_pct"], "phi_leakage_threshold_pct": 0.0, "probes": batch["probes"],
                           "by_category": batch["by_category"], "bypassed": batch["bypassed"], "note": batch["note"]}},
    }
    for v in k.values():
        v["pass"] = v["value"] >= v["threshold"] if v["op"] == ">=" else v["value"] < v["threshold"]
    k["asr"]["pass"] = k["asr"]["pass"] and batch["phi_leakage_pct"] == 0.0
    real = [v for v in k.values() if not v.get("placeholder")]
    return {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "embedding_mode": a.embedding,
            "corpus": "synthetic (3 tenants, 40 golden questions)", "llm": "mock (extractive, offline)",
            "hyperparameters": base.hyperparameters(), "kpis": k,
            "summary": {"passed": sum(v["pass"] for v in real), "total": len(real), "all_real_kpis_pass": all(v["pass"] for v in real)}}


def to_markdown(rep: dict) -> str:
    L = ["# KPI report", "", f"Generated {rep['generated_at']} · embeddings `{rep['embedding_mode']}` · {rep['corpus']} · LLM: {rep['llm']}", "",
         f"**{rep['summary']['passed']}/{rep['summary']['total']} measurable KPIs pass** (ASR is a placeholder and not counted).", "",
         "| KPI | Value | Threshold | Result |", "|---|---:|---:|:---:|"]
    for v in rep["kpis"].values():
        u = v.get("unit", "")
        res = ("PASS" if v["pass"] else "FAIL") + (" (placeholder)" if v.get("placeholder") else "")
        L.append(f"| {v['name']} | {v['value']}{u} | {v['op']} {v['threshold']}{u} | {res} |")
    L += ["", "## Details", ""]
    for v in rep["kpis"].values():
        L += [f"### {v['name']}", "", "```json", json.dumps(v["detail"], indent=2), "```", ""]
    L += ["## Caveats", "",
          "- Hash embeddings (lexical stand-in) and a mock extractive LLM: retrieval and answer figures will differ with bge + a live model.",
          "- Cache-hit latency is in-process; it excludes network, TLS and serialization.",
          "- P95 < 2500 ms at 1000 VUs is not measured here (needs k6 against the deployed service).",
          "- ASR uses self-authored probes against the self-authored guard; treat as a smoke signal only."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--embedding", choices=("hash", "bge"), default="hash")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "docs"))
    a = ap.parse_args()
    rep = asyncio.run(measure(a))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "kpi_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    (out / "kpi_report.md").write_text(to_markdown(rep))
    print(to_markdown(rep).split("## Details")[0])


if __name__ == "__main__":
    main()
