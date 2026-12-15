"""Redis-backed semantic cache (fakeredis in local mode; see src/storage/cache.make_redis).

Per tenant (`sc:<tenant>` hash) each entry holds the query embedding, the pruned 2-hop subgraph, the final LLM context and
the verified, PHI-scrubbed answer. A lookup hits when cosine(query, cached query) >= threshold (default 0.94) AND both
questions name the same canonical entities, so a one-drug swap never returns another drug's answer.
Keys are tenant-scoped (no cross-tenant reads), entries expire after `ttl_s`, and hit/miss counters live in `scstats:<tenant>`.
Only verified answers are stored (the caller enforces this).
"""
from __future__ import annotations

import base64
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from src.config import Settings, get_settings
from src.pipelines.index.embedder import Embedder


@dataclass
class CacheHit:
    similarity: float
    query: str
    payload: dict[str, Any]   # answer, citations, faithfulness, seed_entities, subgraph, context


class SemanticCache:
    def __init__(self, client: Any, embedder: Embedder, threshold: float | None = None, ttl_s: int | None = None,
                 max_entries: int = 500, settings: Settings | None = None) -> None:
        self.r, self.embedder, self.max_entries = client, embedder, max_entries
        self._threshold, self._ttl, self._settings = threshold, ttl_s, settings or get_settings()

    @property
    def threshold(self) -> float:  # read live so PUT /config takes effect
        return self._threshold if self._threshold is not None else self._settings.cache_threshold

    @property
    def ttl_s(self) -> int:
        return self._ttl if self._ttl is not None else self._settings.cache_ttl_s

    @staticmethod
    def _key(tenant_id: str) -> str:
        return f"sc:{tenant_id}"

    @staticmethod
    def _stats_key(tenant_id: str) -> str:
        return f"scstats:{tenant_id}"

    def _vec(self, text: str) -> np.ndarray:
        return np.asarray(self.embedder.encode_queries([text])[0], dtype=np.float32)

    def lookup(self, tenant_id: str, query: str, entities: Iterable[str] = (), threshold: float | None = None) -> CacheHit | None:
        key, now = self._key(tenant_id), time.time()
        q, ents = self._vec(query), sorted(set(entities))
        best: tuple[float, dict[str, Any]] | None = None
        expired: list[str] = []
        for field_id, blob in self.r.hgetall(key).items():
            e = json.loads(blob)
            if e["expires"] < now:
                expired.append(field_id)
                continue
            if e["entities"] != ents:
                continue
            v = np.frombuffer(base64.b64decode(e["vec"]), dtype=np.float32)
            sim = float(q @ v) / max(float(np.linalg.norm(q) * np.linalg.norm(v)), 1e-12)
            if best is None or sim > best[0]:
                best = (sim, e)
        if expired:
            self.r.hdel(key, *expired)
        hit = best is not None and best[0] >= (self.threshold if threshold is None else threshold)
        self.r.hincrby(self._stats_key(tenant_id), "hits" if hit else "misses", 1)
        return CacheHit(round(best[0], 4), best[1]["query"], best[1]["payload"]) if hit and best else None

    def store(self, tenant_id: str, query: str, payload: dict[str, Any], entities: Iterable[str] = (), ttl_s: int | None = None) -> None:
        key, now = self._key(tenant_id), time.time()
        ttl = ttl_s or self.ttl_s
        entry = {"query": query, "entities": sorted(set(entities)), "payload": payload, "ts": now, "expires": now + ttl,
                 "vec": base64.b64encode(self._vec(query).tobytes()).decode()}
        self.r.hset(key, uuid.uuid4().hex, json.dumps(entry))
        cur = self.r.ttl(key)   # never shorten the hash TTL below a longer-lived (aggressive-mode) entry already in it
        self.r.expire(key, max(ttl, cur if isinstance(cur, int) and cur > 0 else 0))
        if self.r.hlen(key) > self.max_entries:  # evict the oldest
            rows = sorted((json.loads(v)["ts"], k) for k, v in self.r.hgetall(key).items())
            self.r.hdel(key, *[k for _, k in rows[: len(rows) - self.max_entries]])

    def stats(self, tenant_id: str) -> dict[str, Any]:
        raw = self.r.hgetall(self._stats_key(tenant_id))
        hits, misses = int(raw.get("hits", 0)), int(raw.get("misses", 0))
        total = hits + misses
        return {"tenant_id": tenant_id, "hits": hits, "misses": misses, "lookups": total,
                "hit_rate": round(hits / total, 4) if total else 0.0, "entries": int(self.r.hlen(self._key(tenant_id)))}

    def invalidate(self, tenant_id: str) -> None:
        """Call after re-ingesting a tenant's documents (counters are kept)."""
        self.r.delete(self._key(tenant_id))
