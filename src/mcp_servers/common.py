"""Shared helpers for the MCP servers (FastMCP; stdio or streamable HTTP)."""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from typing import Callable

from mcp.server.fastmcp import FastMCP

TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
TRANSPORTS = ("stdio", "streamable-http")


def check_tenant(tenant_id: str) -> str:
    """Validate a hospital_tenant_id. Every tenant-scoped tool calls this first.

    MCP_ALLOWED_TENANTS (comma separated) optionally restricts a deployment to specific tenants.
    Per-user authentication/authorisation happens at the API layer; this is a defensive scope check."""
    if not isinstance(tenant_id, str) or not TENANT_RE.match(tenant_id):
        raise ValueError("tenant_id is required and must match [A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
    allowed = {t.strip() for t in os.environ.get("MCP_ALLOWED_TENANTS", "").split(",") if t.strip()}
    if allowed and tenant_id not in allowed:
        raise PermissionError(f"tenant {tenant_id!r} is not permitted on this server")
    return tenant_id


def check_text(value: str, name: str, max_len: int = 200) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(value) > max_len:
        raise ValueError(f"{name} exceeds {max_len} characters")
    return value.strip()


def run_cli(name: str, build: Callable[..., FastMCP], default_port: int, argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog=name, description=f"{name} MCP server")
    ap.add_argument("--transport", choices=TRANSPORTS, default=os.environ.get("MCP_SERVER_TRANSPORT", "stdio"))
    ap.add_argument("--host", default=os.environ.get("MCP_SERVER_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("MCP_SERVER_PORT", default_port)))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)  # never write to stdout (stdio transport)
    build(host=a.host, port=a.port).run(transport=a.transport)
