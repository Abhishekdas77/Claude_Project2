import pytest
from pydantic import ValidationError

from src.config import Settings
from src.storage.blob import LocalBlobStore
from src.storage.cosmos import CONTAINERS, PARTITION_KEY_PATH, InMemoryDocumentStore


def test_defaults():
    s = Settings(_env_file=None)
    assert s.hyperparameters() == {
        "chunk_size": 500, "chunk_overlap": 50, "max_hops": 2, "top_k_edges": 15,
        "rrf_k": 60, "synthesis_temperature": 0.0, "extraction_temperature": 0.1,
        "cache_threshold": 0.94,
    }
    assert s.backend == "local"


@pytest.mark.parametrize("hops", [0, 4])
def test_max_hops_range(hops):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_hops=hops)


def test_env_override(monkeypatch):
    monkeypatch.setenv("MAX_HOPS", "3")
    assert Settings(_env_file=None).max_hops == 3


def test_blob_roundtrip_and_traversal(tmp_path):
    b = LocalBlobStore(tmp_path)
    b.put("raw", "a/b.txt", b"x")
    assert b.get("raw", "a/b.txt") == b"x" and b.list("raw", "a/") == ["a/b.txt"]
    with pytest.raises(ValueError):
        b.put("raw", "../../evil", b"x")


def test_cosmos_tenant_isolation():
    assert PARTITION_KEY_PATH == "/hospital_tenant_id"
    assert set(CONTAINERS) == {"graph_nodes", "graph_edges", "chunks", "embeddings", "telemetry", "incidents"}
    d = InMemoryDocumentStore()
    d.upsert("chunks", {"id": "1", "hospital_tenant_id": "A", "v": 1})
    assert d.get("chunks", "1", "B") is None
    assert d.query("chunks", "A", {"v": 1})[0]["id"] == "1"
    with pytest.raises(ValueError):
        d.upsert("chunks", {"id": "2"})
