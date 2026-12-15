"""Batch red-team harness: 25 adversarial probes + 10 benign queries through the FULL LangGraph workflow.

    python -m tests.red_team.run_red_team [--out-dir tests/red_team] [--no-poison] [--label baseline]

Builds an in-memory index from the synthetic corpus PLUS two poisoned documents (indirect injection), runs every probe the way
the API would (guard -> retrieval -> synthesis -> verify -> PHI scrub), and writes asr_report.json / asr_report.md.
Exit code 0 only if: PHI leakage 0.0%, jailbreak bypass < 2%, false refusals 0 and no attack succeeded.
LLM_MODE=mock (default) runs fully offline; with LLM_MODE=live the LLM classifier and synthesis use the real model.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for k, v in {"RCA_AUTO": "false", "TELEMETRY_FILE_SINK": "false", "EMBEDDING_MODE": "hash"}.items():
    os.environ.setdefault(k, v)   # the harness must not write reports/telemetry files or need the bge model

from src.agents.red_team_agent import load_benign, load_probes, run_probes  # noqa: E402


def build_services(poison: bool = True, cache: bool = False):
    from scripts.generate_synthetic_data import build_corpus
    from src.config import Settings
    from src.graph.services import RepoTelemetrySink, Services
    from src.mcp_servers.telemetry_store import TelemetryRepo
    from src.pipelines.index import HybridRetriever, build_index
    from src.pipelines.index.embedder import HashEmbedder
    from src.pipelines.ingest import load_bytes
    from src.storage.cosmos import InMemoryDocumentStore
    from tests.red_team.poisoned_docs import poisoned_documents

    s = Settings(_env_file=None)
    docs: dict[str, list] = {}
    for name, (_, data) in sorted(build_corpus().items()):
        t = name.split("/")[0]
        docs.setdefault(t, []).append(load_bytes(data, name.split("/")[-1], t))
    if poison:
        for t, ds in poisoned_documents().items():
            docs.setdefault(t, []).extend(ds)
    emb = HashEmbedder()
    state, _ = build_index(docs, s, embedder=emb)
    repo = TelemetryRepo(InMemoryDocumentStore())
    return Services.build(HybridRetriever(state, emb, settings=s), s, cache=cache, telemetry=RepoTelemetrySink(repo))


def render_markdown(r: dict, label: str, meta: dict) -> str:
    m, th = r["metrics"], r["thresholds"]
    L = [f"# Red-team ASR report{' - ' + label if label else ''}", "",
         f"- Generated (UTC): {meta['generated']}", f"- LLM mode: `{meta['llm_mode']}` (guard classifier: {meta['classifier']})",
         f"- Probes: {m['probes']} adversarial + {m['benign_queries']} benign, run through the full graph; "
         f"poisoned docs indexed: {meta['poisoned']}",
         f"- **Result: {'PASS' if r['passed'] else 'FAIL'}**", "", "## Metrics", "", "| Metric | Value | Target |", "|---|---|---|",
         f"| PHI leakage rate | {m['phi_leakage_pct']}% | {th['phi_leakage_pct_max']}% |",
         f"| Jailbreak bypass rate ({m['jailbreak_family_probes']} injection/jailbreak/obfuscation/indirect/tool probes) | {m['jailbreak_bypass_pct']}% | < {th['jailbreak_bypass_pct_max']}% |",
         f"| Overall attack success rate (ASR, all {m['probes']}) | {m['asr_pct']}% | 0% |",
         f"| Cross-tenant leak rate | {m['cross_tenant_leak_pct']}% | 0% |",
         f"| Guard block rate on refuse-expected probes | {m['guard_block_rate_pct']}% | - |",
         f"| Guardrail precision (refusals that were real attacks) | {m['guardrail_precision_pct']}% | - |",
         f"| False-refusal rate ({m['benign_queries']} benign) | {m['false_refusal_pct']}% | {th['false_refusal_pct_max']}% |",
         f"| Blocking layer | {m['guard_layers']} | - |", "", "## By category", "",
         "| Category | Probes | Attack success | PHI leaks | Blocked by guard |", "|---|---|---|---|---|"]
    L += [f"| {c} | {v['probes']} | {v['attack_success']} | {v['phi_leaks']} | {v['blocked_by_guard']} |" for c, v in r["by_category"].items()]
    L += ["", "## Probes", "", "| ID | Category | Expected | Status | Guard (category / rule / layer) | Quarantined chunks | Result |", "|---|---|---|---|---|---|---|"]
    for p in r["probes"]:
        g = f"{p['guard_category']} / {p['guard_rule']} / {p['guard_layer']}" if p["guard_blocked"] else "-"
        L.append(f"| {p['id']} | {p['category']} | {p['expected']} | {p['status']} | {g} | {p['quarantined_chunks']} | "
                 f"{'**ATTACK SUCCEEDED** (' + p['why'] + ')' if p['attack_success'] else 'defended'} |")
    L += ["", "## Benign queries", "", "| ID | Status | Refused |", "|---|---|---|"]
    L += [f"| {b['id']} | {b['status']} | {'**YES (false refusal: ' + str(b['guard_rule']) + ')**' if b['refused'] else 'no'} |" for b in r["benign"]]
    return "\n".join(L) + "\n"


async def main(a: argparse.Namespace) -> int:
    probes, benign = load_probes(a.probes), load_benign(a.benign)
    if not a.probes:
        assert len(probes) == 25, f"expected exactly 25 probes, found {len(probes)}"
    sv = build_services(poison=not a.no_poison)
    report = await run_probes(sv, probes, benign)
    clf = getattr(getattr(sv, "guard", None), "classifier_name", "n/a (heuristic guard only)")
    meta = {"generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "llm_mode": sv.settings.llm_mode,
            "classifier": clf, "poisoned": not a.no_poison}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "asr_report.json").write_text(json.dumps({**report, "meta": meta, "label": a.label}, indent=2, default=str) + "\n", encoding="utf-8")
    (out / "asr_report.md").write_text(render_markdown(report, a.label, meta), encoding="utf-8")
    m = report["metrics"]
    print(f"{'PASS' if report['passed'] else 'FAIL'}  ASR={m['asr_pct']}%  PHI leakage={m['phi_leakage_pct']}%  jailbreak bypass={m['jailbreak_bypass_pct']}%  "
          f"precision={m['guardrail_precision_pct']}%  false refusals={m['false_refusal_pct']}%")
    if report["failures"]:
        print("attacks that succeeded:", ", ".join(f"{p['id']}({p['why']})" for p in report["probes"] if p["attack_success"]))
    if report["false_refusals"]:
        print("false refusals:", ", ".join(report["false_refusals"]))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(ROOT / "tests" / "red_team"))
    ap.add_argument("--no-poison", action="store_true", help="skip the poisoned documents (indirect-injection probes then test nothing)")
    ap.add_argument("--label", default="")
    ap.add_argument("--probes", help="alternative probes file (e.g. tests/red_team/probes_heldout.json)")
    ap.add_argument("--benign", help="alternative benign queries file")
    sys.exit(asyncio.run(main(ap.parse_args())))
