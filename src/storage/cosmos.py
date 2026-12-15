"""Document store (graph, chunks, embeddings, telemetry, incidents).

Every container is partitioned by /hospital_tenant_id, so every operation requires a
tenant id (there is deliberately no cross-tenant query API). Local mode is an in-memory
dict stand-in that can persist to JSON files (data/local/cosmos) between processes.

Azure: the `embeddings` container is created with a vector embedding policy + DiskANN
index when the SDK/account supports it; otherwise it falls back to a plain container
(vector search then runs client-side over the tenant partition). See README/docs.
"""
from __future__ import annotations

import copy
import json
import logging
import re
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.config import Settings, get_settings

log = logging.getLogger(__name__)

PARTITION_KEY_PATH = "/hospital_tenant_id"
PARTITION_KEY_FIELD = "hospital_tenant_id"
CONTAINERS = (
    "graph_nodes",
    "graph_edges",
    "chunks",
    "embeddings",
    "telemetry",
    "incidents",
)
VECTOR_FIELD = "vector"
_SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")

Item = dict[str, Any]


def _check(container: str) -> None:
    if container not in CONTAINERS:
        raise ValueError(f"unknown container {container!r}; expected one of {CONTAINERS}")


def _check_tenant(tenant_id: str) -> None:
    if not tenant_id or not isinstance(tenant_id, str):
        raise ValueError("tenant_id is required")


def _validate_item(container: str, item: Item) -> None:
    _check(container)
    for key in ("id", PARTITION_KEY_FIELD):
        if not item.get(key):
            raise ValueError(f"item missing required field {key!r}")


def _safe_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    filters = filters or {}
    for k in filters:
        if not k.replace("_", "").isalnum():  # field names are interpolated into SQL
            raise ValueError(f"invalid filter field {k!r}")
    return filters


class DocumentStore(ABC):
    @abstractmethod
    def upsert(self, container: str, item: Item) -> Item:
        """Item must contain `id` and `hospital_tenant_id`."""

    @abstractmethod
    def get(self, container: str, item_id: str, tenant_id: str) -> Item | None: ...

    @abstractmethod
    def query(
        self, container: str, tenant_id: str, filters: dict[str, Any] | None = None
    ) -> list[Item]:
        """Equality-filter query within one tenant partition."""

    @abstractmethod
    def delete(self, container: str, item_id: str, tenant_id: str) -> None: ...

    def bulk_upsert(self, container: str, items: Iterable[Item]) -> int:
        n = 0
        for it in items:
            self.upsert(container, it)
            n += 1
        return n

    def vector_search(
        self, container: str, tenant_id: str, vector: list[float] | np.ndarray, k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[Item, float]]:
        """Top-k cosine search inside ONE tenant partition (client-side default)."""
        _check_tenant(tenant_id)
        rows = [r for r in self.query(container, tenant_id, filters) if VECTOR_FIELD in r]
        if not rows:
            return []
        mat = np.asarray([r[VECTOR_FIELD] for r in rows], dtype=np.float32)
        q = np.asarray(vector, dtype=np.float32)
        sims = (mat @ q) / (np.linalg.norm(mat, axis=1) * (np.linalg.norm(q) or 1.0) + 1e-12)
        order = np.argsort(-sims, kind="stable")[:k]
        return [(rows[i], float(sims[i])) for i in order]

    def flush(self) -> None:
        """Persist (local mode); no-op for remote stores."""

    def refresh(self) -> None:
        """Pick up writes made by other processes (local file mode); no-op for remote stores."""


class ReadOnlyDocumentStore(DocumentStore):
    """Wraps a store and rejects every mutation (used by the read-only graph MCP server)."""

    def __init__(self, inner: DocumentStore) -> None:
        self._inner = inner

    def _deny(self, *_a, **_k):
        raise PermissionError("read-only store: writes are not permitted")

    upsert = delete = bulk_upsert = _deny  # type: ignore[assignment]

    def get(self, container, item_id, tenant_id):
        return self._inner.get(container, item_id, tenant_id)

    def query(self, container, tenant_id, filters=None):
        return self._inner.query(container, tenant_id, filters)

    def vector_search(self, container, tenant_id, vector, k, filters=None):
        return self._inner.vector_search(container, tenant_id, vector, k, filters)

    def refresh(self) -> None:
        self._inner.refresh()

    def flush(self) -> None:  # nothing can be dirty
        return None


class InMemoryDocumentStore(DocumentStore):
    def __init__(self, persist_dir: str | Path | None = None) -> None:
        self._data: dict[str, dict[tuple[str, str], Item]] = {c: {} for c in CONTAINERS}
        self._lock = threading.Lock()
        self._dirty: set[tuple[str, str]] = set()
        self._dir = Path(persist_dir) if persist_dir else None
        self._mtimes: dict[Path, int] = {}
        self.refresh()

    # --- persistence (local fallback for Cosmos) ---
    def refresh(self) -> None:
        """(Re)load partitions whose backing file changed on disk (e.g. written by another process)."""
        if not self._dir:
            return
        with self._lock:
            for c in CONTAINERS:
                d = self._dir / c
                if not d.is_dir():
                    continue
                for f in sorted(d.glob("*.json")):
                    m = f.stat().st_mtime_ns
                    if self._mtimes.get(f) == m:
                        continue
                    self._data[c] = {k: v for k, v in self._data[c].items() if k[0] != f.stem}
                    for it in json.loads(f.read_text(encoding="utf-8")):
                        self._data[c][(it[PARTITION_KEY_FIELD], it["id"])] = it
                    self._mtimes[f] = m

    def flush(self) -> None:
        if not self._dir:
            return
        with self._lock:
            for c, tenant in sorted(self._dirty):
                items = [v for (t, _), v in self._data[c].items() if t == tenant]
                d = self._dir / c
                d.mkdir(parents=True, exist_ok=True)
                path = d / f"{tenant}.json"
                if items:
                    path.write_text(json.dumps(items, separators=(",", ":")), encoding="utf-8")
                    self._mtimes[path] = path.stat().st_mtime_ns
                else:
                    path.unlink(missing_ok=True)
            self._dirty.clear()

    def _mark(self, container: str, tenant: str) -> None:
        if self._dir:
            if not _SAFE.match(tenant):
                raise ValueError(f"tenant id {tenant!r} not usable as a local file name")
            self._dirty.add((container, tenant))

    # --- API ---
    def upsert(self, container: str, item: Item) -> Item:
        _validate_item(container, item)
        stored = copy.deepcopy(item)
        with self._lock:
            self._data[container][(item[PARTITION_KEY_FIELD], item["id"])] = stored
            self._mark(container, item[PARTITION_KEY_FIELD])
        return copy.deepcopy(stored)

    def get(self, container: str, item_id: str, tenant_id: str) -> Item | None:
        _check(container)
        with self._lock:
            found = self._data[container].get((tenant_id, item_id))
        return copy.deepcopy(found) if found else None

    def query(
        self, container: str, tenant_id: str, filters: dict[str, Any] | None = None
    ) -> list[Item]:
        _check(container)
        _check_tenant(tenant_id)
        with self._lock:
            rows = [v for (t, _), v in self._data[container].items() if t == tenant_id]
        for k, want in (filters or {}).items():
            rows = [r for r in rows if r.get(k) == want]
        return copy.deepcopy(rows)

    def delete(self, container: str, item_id: str, tenant_id: str) -> None:
        _check(container)
        with self._lock:
            self._data[container].pop((tenant_id, item_id), None)
            self._mark(container, tenant_id)


class AzureCosmosDocumentStore(DocumentStore):
    def __init__(self, endpoint: str, key: str, database: str, vector_dims: int = 768) -> None:
        from azure.cosmos import CosmosClient, PartitionKey  # lazy

        self._PartitionKey = PartitionKey
        self.vector_dims = vector_dims
        self.vector_enabled = True
        client = CosmosClient(endpoint, credential=key)
        self._db = client.create_database_if_not_exists(id=database)
        self._containers = {name: self._create(name) for name in CONTAINERS}

    def _create(self, name: str):
        pk = self._PartitionKey(path=PARTITION_KEY_PATH)
        if name == "embeddings":
            try:
                return self._db.create_container_if_not_exists(
                    id=name,
                    partition_key=pk,
                    vector_embedding_policy={
                        "vectorEmbeddings": [{
                            "path": f"/{VECTOR_FIELD}", "dataType": "float32",
                            "distanceFunction": "cosine", "dimensions": self.vector_dims,
                        }]
                    },
                    indexing_policy={
                        "indexingMode": "consistent", "automatic": True,
                        "includedPaths": [{"path": "/*"}],
                        "excludedPaths": [{"path": f"/{VECTOR_FIELD}/*"}, {"path": '/"_etag"/?'}],
                        "vectorIndexes": [{"path": f"/{VECTOR_FIELD}", "type": "diskANN"}],
                    },
                )
            except Exception as exc:  # old SDK (TypeError) or account without vector search
                log.warning("Cosmos vector policy/DiskANN unavailable (%s); using plain container "
                            "with client-side vector search", exc)
                self.vector_enabled = False
        return self._db.create_container_if_not_exists(id=name, partition_key=pk)

    def upsert(self, container: str, item: Item) -> Item:
        _validate_item(container, item)
        return self._containers[container].upsert_item(item)

    def get(self, container: str, item_id: str, tenant_id: str) -> Item | None:
        from azure.cosmos.exceptions import CosmosResourceNotFoundError

        _check(container)
        _check_tenant(tenant_id)
        try:
            return self._containers[container].read_item(item=item_id, partition_key=tenant_id)
        except CosmosResourceNotFoundError:
            return None

    def _where(self, filters: dict[str, Any] | None) -> tuple[str, list[dict[str, Any]]]:
        filters = _safe_filters(filters)
        where = "".join(f" AND c.{k} = @f{i}" for i, k in enumerate(filters))
        return where, [{"name": f"@f{i}", "value": v} for i, v in enumerate(filters.values())]

    def query(
        self, container: str, tenant_id: str, filters: dict[str, Any] | None = None
    ) -> list[Item]:
        _check(container)
        _check_tenant(tenant_id)
        where, params = self._where(filters)
        rows = list(
            self._containers[container].query_items(
                query=f"SELECT * FROM c WHERE 1=1{where}", parameters=params,
                partition_key=tenant_id,  # single-partition query; never cross-tenant
            )
        )
        return [r for r in rows if r.get(PARTITION_KEY_FIELD) == tenant_id]  # defense in depth

    def vector_search(self, container, tenant_id, vector, k, filters=None):
        if not (self.vector_enabled and container == "embeddings"):
            return super().vector_search(container, tenant_id, vector, k, filters)
        _check_tenant(tenant_id)
        where, params = self._where(filters)
        q = (f"SELECT TOP @k c.id, c.item_id, c.granularity, c.hospital_tenant_id, "
             f"VectorDistance(c.{VECTOR_FIELD}, @v) AS score FROM c WHERE 1=1{where} "
             f"ORDER BY VectorDistance(c.{VECTOR_FIELD}, @v)")
        rows = list(self._containers[container].query_items(
            query=q, parameters=[{"name": "@k", "value": int(k)},
                                 {"name": "@v", "value": [float(x) for x in vector]}, *params],
            partition_key=tenant_id))
        return [(r, float(r["score"])) for r in rows if r.get(PARTITION_KEY_FIELD) == tenant_id]

    def delete(self, container: str, item_id: str, tenant_id: str) -> None:
        from azure.cosmos.exceptions import CosmosResourceNotFoundError

        _check(container)
        _check_tenant(tenant_id)
        try:
            self._containers[container].delete_item(item=item_id, partition_key=tenant_id)
        except CosmosResourceNotFoundError:
            pass


_local_singleton: InMemoryDocumentStore | None = None


def get_document_store(settings: Settings | None = None) -> DocumentStore:
    global _local_singleton
    s = settings or get_settings()
    if s.backend == "azure":
        if not (s.cosmos_endpoint and s.cosmos_key):
            raise RuntimeError("BACKEND=azure requires COSMOS_ENDPOINT and COSMOS_KEY")
        return AzureCosmosDocumentStore(
            s.cosmos_endpoint, s.cosmos_key.get_secret_value(), s.cosmos_database
        )
    if _local_singleton is None:  # shared so all components see the same data
        _local_singleton = InMemoryDocumentStore(persist_dir=Path(s.local_data_dir) / "cosmos")
    return _local_singleton
