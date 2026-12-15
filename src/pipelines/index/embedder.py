"""Embeddings (BAAI/bge-base-en-v1.5) at three granularities.

  entity    canonical entity description  (name, type, aliases, codes, description)
  community Louvain community summaries   (see community.py)
  chunk     parent chunks                 (the ~500-token chunk that triples cite via provenance)

Vectors are L2-normalised float32, encoded in batches, so inner product == cosine.
"""
from __future__ import annotations

import hashlib
import re
from typing import Literal, Protocol, Sequence

import numpy as np

from src.config import Settings, get_settings

Granularity = Literal["entity", "community", "chunk"]
GRANULARITIES: tuple[Granularity, ...] = ("entity", "community", "chunk")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def l2_normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(n, 1e-12)


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...
    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """BAAI/bge-base-en-v1.5 (768-d). Queries get the recommended BGE instruction prefix."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.name = model_name
        self.batch_size = batch_size
        self._m = SentenceTransformer(model_name)
        self.dim = int(self._m.get_sentence_embedding_dimension())

    def _enc(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        v = self._m.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)
        return l2_normalize(v)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._enc(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._enc([BGE_QUERY_PREFIX + t for t in texts])


class HashEmbedder:
    """Deterministic offline stand-in: hashed word + char-trigram bag, L2-normalised.
    Lexical only (no semantics); for unit tests and fast dev loops."""

    def __init__(self, dim: int = 256) -> None:
        self.name, self.dim = f"hash-{dim}", dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = text.lower()
        feats = re.findall(r"[a-z0-9]+", t)
        feats += [t[i:i + 3] for i in range(len(t) - 2)]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:8], "little")
            v[h % self.dim] += 1.0
        return v

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vec(t) for t in texts]))

    encode_queries = encode


def get_embedder(settings: Settings | None = None) -> Embedder:
    s = settings or get_settings()
    if s.embedding_mode == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(s.embedding_model, s.embedding_batch_size)


# ------------------------------------------------------------------ text builders
def entity_text(name: str, type_: str, description: str, aliases: Sequence[str], codes: dict[str, str]) -> str:
    parts = [f"{name} ({type_})."]
    if description and description.lower() != name.lower():
        parts.append(description + ".")
    if aliases:
        parts.append("Also known as: " + ", ".join(aliases) + ".")
    if codes:
        parts.append("Codes: " + ", ".join(f"{k} {v}" for k, v in sorted(codes.items())) + ".")
    return " ".join(parts)
