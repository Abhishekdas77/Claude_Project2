import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client as streamablehttp_client

from tests.mcp.conftest import ROOT, http_server


@asynccontextmanager
async def open_session(kind: str, module: str, env: dict[str, str]):
    """Live MCP client session against a real server subprocess (stdio or streamable HTTP)."""
    if kind == "stdio":
        params = StdioServerParameters(command=sys.executable, args=["-m", module], env={**os.environ, **env}, cwd=str(ROOT))
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                yield s
    else:
        async with http_server(module, env) as url:
            async with streamablehttp_client(url) as (r, w, _):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    yield s


async def ok(session: ClientSession, name: str, **args):
    res = await session.call_tool(name, args)
    assert not res.isError, f"{name} failed: {res.content}"
    return res.structuredContent


async def err(session: ClientSession, name: str, **args) -> str:
    res = await session.call_tool(name, args)
    assert res.isError, f"{name} should have failed, got {res.structuredContent}"
    return " ".join(getattr(c, "text", "") for c in res.content)
