"""Blob storage (raw docs, graph snapshots): local filesystem or Azure Blob."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.config import Settings, get_settings


class BlobStore(ABC):
    @abstractmethod
    def put(self, container: str, name: str, data: bytes) -> None: ...

    @abstractmethod
    def get(self, container: str, name: str) -> bytes: ...

    @abstractmethod
    def exists(self, container: str, name: str) -> bool: ...

    @abstractmethod
    def list(self, container: str, prefix: str = "") -> list[str]: ...

    @abstractmethod
    def delete(self, container: str, name: str) -> None: ...


class LocalBlobStore(BlobStore):
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root) / "blob"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, container: str, name: str) -> Path:
        base = (self.root / container).resolve()
        p = (base / name).resolve()
        if base != p and base not in p.parents:  # block path traversal
            raise ValueError(f"invalid blob name: {name!r}")
        return p

    def put(self, container: str, name: str, data: bytes) -> None:
        p = self._path(container, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def get(self, container: str, name: str) -> bytes:
        p = self._path(container, name)
        if not p.is_file():
            raise FileNotFoundError(f"{container}/{name}")
        return p.read_bytes()

    def exists(self, container: str, name: str) -> bool:
        return self._path(container, name).is_file()

    def list(self, container: str, prefix: str = "") -> list[str]:
        base = (self.root / container).resolve()
        if not base.is_dir():
            return []
        names = (str(p.relative_to(base)) for p in base.rglob("*") if p.is_file())
        return sorted(n for n in names if n.startswith(prefix))

    def delete(self, container: str, name: str) -> None:
        self._path(container, name).unlink(missing_ok=True)


class AzureBlobStore(BlobStore):
    def __init__(self, connection_string: str) -> None:
        from azure.storage.blob import BlobServiceClient  # lazy: optional in local mode

        self._svc = BlobServiceClient.from_connection_string(connection_string)
        self._known: set[str] = set()

    def _container(self, container: str):
        client = self._svc.get_container_client(container)
        if container not in self._known:
            if not client.exists():
                client.create_container()
            self._known.add(container)
        return client

    def put(self, container: str, name: str, data: bytes) -> None:
        self._container(container).upload_blob(name, data, overwrite=True)

    def get(self, container: str, name: str) -> bytes:
        return self._container(container).download_blob(name).readall()

    def exists(self, container: str, name: str) -> bool:
        return self._container(container).get_blob_client(name).exists()

    def list(self, container: str, prefix: str = "") -> list[str]:
        return sorted(
            b.name for b in self._container(container).list_blobs(name_starts_with=prefix or None)
        )

    def delete(self, container: str, name: str) -> None:
        self._container(container).delete_blob(name)


def get_blob_store(settings: Settings | None = None) -> BlobStore:
    s = settings or get_settings()
    if s.backend == "azure":
        if s.azure_storage_connection_string is None:
            raise RuntimeError("BACKEND=azure requires AZURE_STORAGE_CONNECTION_STRING")
        return AzureBlobStore(s.azure_storage_connection_string.get_secret_value())
    return LocalBlobStore(s.local_data_dir)
