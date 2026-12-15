"""Redis client factory (fakeredis in local mode, real Redis when REDIS_URL is set). The cache logic is in src/optimization/semantic_cache.py."""
from __future__ import annotations

from src.config import Settings, get_settings


def make_redis(settings: Settings | None = None):
    s = settings or get_settings()
    if s.redis_url and s.backend == "azure":
        import redis

        return redis.Redis.from_url(s.redis_url, decode_responses=True)
    import fakeredis

    return fakeredis.FakeRedis(decode_responses=True)
