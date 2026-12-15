import datetime as dt
import os
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from scripts.generate_synthetic_data import build_corpus
from src.config import Settings
from src.mcp_servers.telemetry_store import TelemetryRepo, iso
from src.pipelines.index import IndexPersistence, build_index
from src.pipelines.index.embedder import HashEmbedder
from src.pipelines.ingest import load_bytes
from src.storage.blob import LocalBlobStore
from src.storage.cosmos import InMemoryDocumentStore

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = Settings(_env_file=None, embedding_mode="hash")
MODULES = {
    "terminology": "src.mcp_servers.clinical_terminology",
    "graph": "src.mcp_servers.cosmos_graph",
    "telemetry": "src.mcp_servers.telemetry_store",
}


@pytest.fixture(scope="session")
def seeded_dir(tmp_path_factory) -> Path:
    """LOCAL_DATA_DIR with the synthetic corpus indexed (graph/chunks/embeddings) + telemetry + incidents."""
    root = tmp_path_factory.mktemp("mcp_data")
    docs: dict = {}
    for name, (_, data) in sorted(build_corpus().items()):
        t = name.split("/")[0]
        docs.setdefault(t, []).append(load_bytes(data, name.split("/")[-1], t))
    state, _ = build_index(docs, SETTINGS, embedder=HashEmbedder())
    store = InMemoryDocumentStore(persist_dir=root / "cosmos")
    IndexPersistence(store, LocalBlobStore(root / "blob"), SETTINGS).save(state)
    repo = TelemetryRepo(store)
    now = dt.datetime.now(dt.timezone.utc)
    for i, v in enumerate([100, 200, 300, 400, 1000]):
        repo.write_metric("HOSP_A", "latency_ms", v, now - dt.timedelta(minutes=4 - i))
    repo.write_metric("HOSP_A", "latency_ms", 99999, now - dt.timedelta(hours=3))  # outside a 15m window
    repo.write_metric("HOSP_B", "latency_ms", 7, now)
    for i in range(3):
        repo.write_trace("HOSP_A", {"trace_id": f"trace{i}", "latency_ms": 100 * (i + 1), "cache_hit": i == 0, "status": "ok"},
                         now - dt.timedelta(minutes=10 - i))
    repo.write_trace("HOSP_B", {"trace_id": "traceB", "latency_ms": 1, "status": "ok"}, now)
    repo.write_incident("HOSP_A", "Cosmos 429 throttling", "high", "RU exhausted", "sre", ["cosmos"], "INC-seed-high")
    old = repo.docs.get("incidents", "INC-seed-high", "HOSP_A")
    repo.write_incident("HOSP_A", "Old low-sev blip", "low", "", "sre", [], "INC-seed-low")
    low = repo.docs.get("incidents", "INC-seed-low", "HOSP_A")
    low["ts"] = iso(now - dt.timedelta(days=3)); repo.docs.upsert("incidents", low)
    repo.write_incident("HOSP_B", "B-only incident", "critical", "", "sre", [], "INC-seed-b")
    store.flush()
    assert old and low
    return root


@pytest.fixture
def server_env(seeded_dir, tmp_path):
    """Per-test COPY of the data dir so write tests don't leak into each other."""
    import shutil
    d = tmp_path / "data"
    shutil.copytree(seeded_dir, d)
    return {"LOCAL_DATA_DIR": str(d), "BACKEND": "local", "MCP_ALLOWED_TENANTS": "", "PYTHONPATH": str(ROOT)}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@asynccontextmanager
async def http_server(module: str, env: dict[str, str]):
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", module, "--transport", "streamable-http", "--port", str(port)],
                            env={**os.environ, **env}, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited: {proc.stderr.read().decode()[-500:]}")
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("server did not start")
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
