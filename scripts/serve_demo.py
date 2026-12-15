"""Run the API + UI offline on the synthetic corpus (hash embeddings, mock LLM, in-memory stores).

    python -m scripts.serve_demo            # http://localhost:8000/  — API key printed below
Needs no Azure, no model download and no `make ingest`. Demo keys only; never reuse them anywhere real.
"""
from __future__ import annotations

import argparse
import os

ADMIN_KEY, USER_KEY = "demo-admin-key-0123456789", "demo-user-key-0123456789"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    os.environ.update({"API_KEYS": f"admin={ADMIN_KEY}:admin:*,viewer={USER_KEY}:user:HOSP_A", "CHAOS_ENABLED": "true",
                       "RCA_AUTO": "true", "TELEMETRY_FILE_SINK": "false", "EMBEDDING_MODE": "hash", "LLM_MODE": "mock"})
    import uvicorn

    from src.api.main import create_app
    from tests.red_team.run_red_team import build_services

    sv = build_services(poison=False, cache=True)   # semantic cache on (in-process fakeredis) so cache-hit paths can be load tested
    print(f"\n  UI:       http://{a.host}:{a.port}/\n  admin key: {ADMIN_KEY}\n  user key:  {USER_KEY} (HOSP_A only)\n")
    uvicorn.run(create_app(services=sv, settings=sv.settings), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
