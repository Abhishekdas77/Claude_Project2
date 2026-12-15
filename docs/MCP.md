# MCP servers

| Server | Tools | Default HTTP port |
|---|---|---|
| mcp-clinical-terminology | `lookup_icd10(query)`, `lookup_rxnorm(query)`, `resolve_canonical_entity(term)` | 8101 |
| mcp-azure-cosmos-graph | `get_subgraph(seed_entities, tenant_id, max_hops, top_k)`, `run_graph_query(query, tenant_id, limit)`, `get_node(node_id, tenant_id)` | 8102 |
| mcp-telemetry-store | `query_metrics(tenant_id, metric, window)`, `list_incidents(tenant_id, severity, since)`, `get_recent_traces(tenant_id, n)`, `write_incident(tenant_id, title, severity, ...)` | 8103 |

Run: `python -m src.mcp_servers.<module> [--transport stdio|streamable-http] [--host H] [--port P]` (HTTP endpoint is `/mcp`),
the console scripts `mcp-clinical-terminology` / `mcp-azure-cosmos-graph` / `mcp-telemetry-store`, or `make mcp` for all three over HTTP.

**Tenant scoping.** Every graph/telemetry tool requires `tenant_id` (validated; optional `MCP_ALLOWED_TENANTS` allowlist) and only
issues single-partition reads. The graph server holds a `ReadOnlyDocumentStore`, so it cannot write. `write_incident` is the only
write in the platform surface; it is idempotent when `incident_id` is given (the client wrapper always supplies one).
`tenant_id` is a *parameter*, not an identity: authenticate the caller and derive the tenant at the API layer.

**Graph query subset** (no eval; tokenised + parsed; mutating keywords rejected; <=3 relationships/steps; <=200 rows):
```
MATCH (a:Drug {name:'Coumadin'})-[r:INTERACTS_WITH|INHIBITS_ENZYME]->(b)<-[:METABOLIZED_BY]-(c)
WHERE r.weight >= 0.7 AND c.type = 'Drug' RETURN a, r, c LIMIT 20      -- or RETURN count(*)
g.V('DRUG:fluconazole').out('INHIBITS_ENZYME').in('METABOLIZED_BY').has('type','Drug').dedup().limit(10)
```
Executed over node documents' adjacency lists (point reads on `graph_nodes`/`graph_edges`, partition = tenant). Node `name` matches
aliases too (`Coumadin` finds warfarin). A full scan (`g.V()`, un-keyed `MATCH`) reads the tenant's node partition.

**Client.** `src/mcp_servers/client.py::MCPToolbox` wraps `langchain-mcp-adapters` `MultiServerMCPClient` (stdio spawns the servers,
or `MCP_TRANSPORT=http`). `ResilientInterceptor`: per-call timeout (`MCP_TIMEOUT_S`), exponential-backoff retry (`MCP_RETRIES`) for
transport failures on known tools, never for execution errors. Tool errors return as error messages the agent can react to.

**Local mode.** The Cosmos stand-in persists to `data/local/cosmos`; servers call `refresh()` before reads so they see data ingested or
written by another process. Telemetry reads filter by time client-side within the tenant partition (fine at hackathon scale; push the
time range into the Cosmos SQL query for production).
