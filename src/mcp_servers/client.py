"""LangChain tool loader for the three MCP servers (langchain-mcp-adapters MultiServerMCPClient).

    box = MCPToolbox()                       # stdio (spawns the servers) or http, per settings.mcp_transport
    tools = await box.get_tools()            # list[BaseTool], usable in LangGraph / create_react_agent
    await box.tool("get_subgraph").ainvoke({...})

Every tool call goes through `ResilientInterceptor`: per-call timeout, bounded exponential-backoff retry for
transport failures on read tools, and an auto-generated idempotency key for write_incident so a retry can never
create a duplicate incident. Tool *execution* errors (bad input, read-only violations, unknown tenant, ...) come back
as error ToolMessages and are NOT retried.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable

from langchain_core.tools import BaseTool, ToolException
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest

from src.config import Settings, get_settings

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]

SERVER_MODULES = {
    "clinical_terminology": "src.mcp_servers.clinical_terminology",
    "cosmos_graph": "src.mcp_servers.cosmos_graph",
    "telemetry_store": "src.mcp_servers.telemetry_store",
}
TOOLS_BY_SERVER = {
    "clinical_terminology": ("lookup_icd10", "lookup_rxnorm", "resolve_canonical_entity"),
    "cosmos_graph": ("get_subgraph", "run_graph_query", "get_node"),
    "telemetry_store": ("query_metrics", "list_incidents", "get_recent_traces", "write_incident"),
}
MCP_EVENTS: deque[dict[str, Any]] = deque(maxlen=200)   # recent MCP tool timeouts / failures (read by the RCA agent)
NON_RETRYABLE = (ValueError, TypeError, PermissionError, ToolException, KeyError)


def default_connections(settings: Settings | None = None, transport: str | None = None,
                        env: dict[str, str] | None = None, urls: dict[str, str] | None = None) -> dict[str, dict[str, Any]]:
    s = settings or get_settings()
    transport = transport or s.mcp_transport
    if transport == "http":
        u = {"clinical_terminology": s.mcp_clinical_terminology_url, "cosmos_graph": s.mcp_cosmos_graph_url,
             "telemetry_store": s.mcp_telemetry_store_url, **(urls or {})}
        return {name: {"transport": "streamable_http", "url": u[name]} for name in SERVER_MODULES}
    child_env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), **(env or {})}
    return {name: {"transport": "stdio", "command": sys.executable, "args": ["-m", mod], "env": child_env}
            for name, mod in SERVER_MODULES.items()}


class ResilientInterceptor:
    """Timeout + retry wrapper around each MCP tool call."""

    def __init__(self, timeout_s: float = 15.0, retries: int = 2, backoff_s: float = 0.25,
                 idempotent: frozenset[str] | None = None, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self.timeout_s, self.retries, self.backoff_s, self._sleep = timeout_s, retries, backoff_s, sleep
        # read tools are safe to retry; write_incident becomes safe once it carries an idempotency key
        self.idempotent = idempotent if idempotent is not None else frozenset(
            t for ts in TOOLS_BY_SERVER.values() for t in ts) 
        self.attempts: list[tuple[str, int]] = []

    async def __call__(self, request: MCPToolCallRequest, handler: Callable[[MCPToolCallRequest], Awaitable[Any]]) -> Any:
        if request.name == "write_incident" and not request.args.get("incident_id"):
            request = request.override(args={**request.args, "incident_id": f"INC-{uuid.uuid4().hex[:10]}"})
        retryable = request.name in self.idempotent
        last: BaseException | None = None
        for attempt in range(self.retries + 1 if retryable else 1):
            self.attempts.append((request.name, attempt))
            try:
                return await asyncio.wait_for(handler(request), timeout=self.timeout_s)
            except asyncio.CancelledError:
                raise
            except NON_RETRYABLE:
                raise
            except Exception as exc:  # timeouts, closed transports, process crashes, ExceptionGroups
                last = exc
                MCP_EVENTS.append({"ts": time.time(), "tool": request.name, "attempt": attempt, "retryable": retryable,
                                   "kind": "timeout" if isinstance(exc, (asyncio.TimeoutError, TimeoutError)) else type(exc).__name__})
                if attempt >= self.retries or not retryable:
                    break
                delay = self.backoff_s * (2 ** attempt)
                log.warning("MCP call %s failed (%s: %s); retry %d/%d in %.2fs", request.name, type(exc).__name__, exc,
                            attempt + 1, self.retries, delay)
                await self._sleep(delay)
        if isinstance(last, (asyncio.TimeoutError, TimeoutError)):
            raise TimeoutError(f"MCP tool {request.name!r} timed out after {self.timeout_s}s") from last
        raise ConnectionError(f"MCP tool {request.name!r} failed: {type(last).__name__}: {last}") from last


class MCPToolbox:
    def __init__(self, connections: dict[str, dict[str, Any]] | None = None, settings: Settings | None = None,
                 timeout_s: float | None = None, retries: int | None = None, backoff_s: float = 0.25) -> None:
        s = settings or get_settings()
        self.interceptor = ResilientInterceptor(timeout_s if timeout_s is not None else s.mcp_timeout_s,
                                                retries if retries is not None else s.mcp_retries, backoff_s)
        self.connections = connections or default_connections(s)
        self.client = MultiServerMCPClient(self.connections, tool_interceptors=[self.interceptor])
        self._tools: dict[str, BaseTool] = {}

    async def get_tools(self, servers: list[str] | None = None) -> list[BaseTool]:
        tools: list[BaseTool] = []
        for name in servers or list(self.connections):
            got = await asyncio.wait_for(self.client.get_tools(server_name=name), timeout=self.interceptor.timeout_s * 2)
            tools += got
        self._tools.update({t.name: t for t in tools})
        return tools

    def tool(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise KeyError(f"tool {name!r} not loaded; call get_tools() first")
        return self._tools[name]
