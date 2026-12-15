"""Build the load-test query files from the golden set: tests/load/queries.json (k6) and queries.csv (JMeter).

    python -m scripts.make_load_data
Columns: tenant, hops (the golden question's hop_count, sent as max_hops), query_json (JSON-string-escaped, no outer quotes: JMeter pastes it
straight into the request body). Synthetic questions only; no PHI.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "load"


def main() -> None:
    items = json.loads((ROOT / "data" / "eval" / "golden_set.json").read_text(encoding="utf-8"))["items"]
    rows = [{"id": i["id"], "tenant": i["tenant_id"], "hops": int(i["hop_count"]), "query": i["question"]} for i in items]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "queries.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    with (OUT / "queries.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["tenant", "hops", "query_json"])
        for r in rows:
            w.writerow([r["tenant"], r["hops"], json.dumps(r["query"])[1:-1]])
    by_hop = {h: sum(r["hops"] == h for r in rows) for h in (1, 2, 3)}
    print(f"{len(rows)} queries -> {OUT}/queries.json, queries.csv  (by hops: {by_hop}; tenants: {sorted({r['tenant'] for r in rows})})")


if __name__ == "__main__":
    main()
