"""API-key auth (X-API-Key), per-key tenant scoping, admin role, sliding-window rate limiting."""
from __future__ import annotations

import hmac
import time
from collections import deque
from dataclasses import dataclass

from fastapi import HTTPException, Request

from src.config import Settings

HEADER = "X-API-Key"


@dataclass(frozen=True)
class Principal:
    name: str
    role: str                       # admin | user
    tenants: frozenset[str]         # {"*"} = all tenants

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def can_access(self, tenant_id: str) -> bool:
        return "*" in self.tenants or tenant_id in self.tenants


def parse_api_keys(raw: str | None) -> list[tuple[str, bytes, Principal]]:
    """'name=secret:role:T1|T2,...' -> [(name, secret_bytes, Principal)]. Raises ValueError on malformed input (fail at startup)."""
    out = []
    for item in (x.strip() for x in (raw or "").split(",") if x.strip()):
        try:
            name, rest = item.split("=", 1)
            secret, role, tenants = rest.split(":", 2)
        except ValueError:
            raise ValueError("API_KEYS entries must look like name=secret:role:TENANT1|TENANT2") from None
        if role not in ("admin", "user") or len(secret) < 16 or not name or not tenants:
            raise ValueError(f"API_KEYS entry {name!r}: role must be admin|user, secret >= 16 chars, tenants non-empty")
        out.append((name, secret.encode(), Principal(name, role, frozenset(t for t in tenants.split("|") if t))))
    return out


class SlidingWindowLimiter:
    """In-process limiter (per replica). check() returns (allowed, remaining, retry_after_s)."""

    def __init__(self, limit: int, window_s: float = 60.0, max_keys: int = 10_000) -> None:
        self.limit, self.window, self.max_keys = limit, window_s, max_keys
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str, now: float | None = None) -> tuple[bool, int, float]:
        now = time.monotonic() if now is None else now
        q = self._hits.setdefault(key, deque())
        while q and q[0] <= now - self.window:
            q.popleft()
        if len(self._hits) > self.max_keys:  # drop idle keys so an attacker can't grow memory
            for k in [k for k, v in self._hits.items() if not v or v[-1] <= now - self.window]:
                self._hits.pop(k, None)
        if len(q) >= self.limit:
            return False, 0, max(q[0] + self.window - now, 0.0)
        q.append(now)
        return True, self.limit - len(q), 0.0


class Auth:
    def __init__(self, settings: Settings) -> None:
        self.keys = parse_api_keys(settings.api_keys.get_secret_value() if settings.api_keys else None)
        self.limiter = SlidingWindowLimiter(settings.rate_limit_per_min)
        self.fail_limiter = SlidingWindowLimiter(20)   # failed attempts per client IP: blunts key guessing

    def _lookup(self, presented: str) -> Principal | None:
        found = None
        for _, secret, principal in self.keys:        # compare against every key: no early exit on a prefix match
            if hmac.compare_digest(secret, presented.encode()):
                found = principal
        return found

    async def __call__(self, request: Request) -> Principal:
        ip = request.client.host if request.client else "unknown"
        presented = request.headers.get(HEADER, "")
        principal = self._lookup(presented) if presented else None
        if principal is None:
            ok, _, retry = self.fail_limiter.check(ip)
            if not ok:
                raise HTTPException(429, "too many failed authentication attempts", headers={"Retry-After": str(int(retry) + 1)})
            raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "ApiKey"})
        ok, remaining, retry = self.limiter.check(principal.name)
        request.state.rate_remaining = remaining
        if not ok:
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(int(retry) + 1)})
        request.state.principal = principal
        return principal


def require_tenant(p: Principal, tenant_id: str) -> None:
    if not p.can_access(tenant_id):
        raise HTTPException(403, "API key is not permitted to access this tenant")


def require_admin(p: Principal) -> None:
    if not p.is_admin:
        raise HTTPException(403, "admin API key required")
