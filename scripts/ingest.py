"""Run the full pipeline end to end and print stats.

    python -m scripts.ingest [--source data/raw] [--tenants HOSP_A HOSP_B] [--no-persist]

docs (Blob raw-docs) -> chunk -> triples -> graph -> communities -> embeddings (3 levels) -> HNSW
-> graph snapshots to Blob + nodes/edges/chunks/embeddings to Cosmos (local files in BACKEND=local).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.pipelines.index import IndexPersistence, build_index, load_documents  # noqa: E402
from src.storage.blob import get_blob_store  # noqa: E402
from src.storage.cosmos import get_document_store  # noqa: E402


def upload_raw(blob, container: str, source: Path) -> int:
    n = 0
    for p in sorted(source.rglob("*")):
        if p.is_file():
            blob.put(container, p.relative_to(source).as_posix(), p.read_bytes())
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(ROOT / "data" / "raw"), help="local dir to upload to the raw-docs container first ('' to skip)")
    ap.add_argument("--tenants", nargs="*", help="limit to these hospital_tenant_ids")
    ap.add_argument("--no-persist", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    s = get_settings()
    blob = get_blob_store(s)
    t0 = time.perf_counter()
    uploaded = upload_raw(blob, s.azure_blob_container_raw, Path(a.source)) if a.source and Path(a.source).is_dir() else 0
    docs = load_documents(blob, s.azure_blob_container_raw, a.tenants)
    if not docs:
        sys.exit("no documents found; run `make data` first")
    state, stats = build_index(docs, s)
    saved = {}
    if not a.no_persist:
        saved = IndexPersistence(get_document_store(s), blob, s).save(state)
    stats.update({"backend": s.backend, "uploaded_raw_files": uploaded, "persisted": saved, "total_seconds": round(time.perf_counter() - t0, 2)})
    print(json.dumps(stats, indent=2))
    print("\ntenant   docs chunks nodes edges comms  secs")
    for t, v in stats["tenants"].items():
        print(f"{t:<8} {v['docs']:>4} {v['chunks']:>6} {v['nodes']:>5} {v['edges']:>5} {v['communities']:>5} {v['seconds']:>5}")
    print(f"{'TOTAL':<8} {stats['docs']:>4} {stats['chunks']:>6} {stats['nodes']:>5} {stats['edges']:>5} {stats['communities']:>5} {stats['total_seconds']:>5}")


if __name__ == "__main__":
    main()
