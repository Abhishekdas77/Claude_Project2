# Healthcare Graph RAG — Project Memory

## Goal
Autonomous Healthcare Graph RAG using LangChain + LangGraph + MCP, with Observability / SRE / RCA / Red-Team agents, deployed on Azure Container Apps, load-tested with k6 + JMeter, submitted via GitHub. 3-hour hackathon: simplest thing that meets a KPI wins. Check `docs/PLAN.md` first and tick items off as you finish them.

## Conventions
- Python 3.11, type hints everywhere, pydantic-settings for config, pytest, structured JSON logging.
- No secrets in git: `.env` (ignored) + `.env.example` (committed).
- Small commits, one per task. Commit messages end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- **Never use real PHI. All data is synthetic.**
- `BACKEND=local|azure`. Local mode (in-memory graph, local files, fakeredis, in-memory Cosmos stand-in) must always work with no Azure; develop local-first, Azure last. All storage goes through the interfaces in `src/storage/`.

## Pipeline (6 steps)
1. Extract triples `{"head","relation","tail","provenance":chunk_id}` from clinical PDFs, DOCX SOPs, FHIR/JSON.
2. Entity-aware semantic chunking, 500 tokens / 50 overlap, preserve section headers, bi-directional chunk<->entity pointers.
3. tiktoken tokenization + canonical entity normalization (brand/generic/ICD-10/RxNorm -> one node ID).
4. `BAAI/bge-base-en-v1.5` embeddings at 3 levels: entity descriptions, community summaries, parent chunks.
5. Hybrid property graph + HNSW index, 1-3 hop traversal.
6. Azure Blob (raw docs, graph snapshots) + Azure Cosmos DB partitioned by `/hospital_tenant_id`.

## Hyperparameters (config, env-overridable, exposed via API)
| Name | Default |
|---|---|
| chunk_size / chunk_overlap | 500 / 50 |
| max_hops | 2 (range 1-3) |
| top_k_edges | 15 |
| rrf_k | 60 |
| synthesis_temperature / extraction_temperature | 0.0 / 0.1 |
| cache_threshold (semantic cache) | 0.94 |

## KPIs (logged by Observability Agent)
- Context Recall@K >= 0.90
- Faithfulness >= 0.95
- Multi-hop accuracy >= 88%
- P95 latency < 2500 ms at 1000 VUs (< 400 ms on cache hit)
- Token reduction >= 40% (log exact %)
- ASR: 0% PHI leakage, < 2% jailbreak bypass

## CO-STAR system prompt (implemented in `src/prompts/co_star.py`; a test checks it matches the lines below verbatim)
- **C**ontext: Enterprise Healthcare Clinical & Regulatory AI Engine for PwC Healthcare Advisory.
- **O**bjective: resolve multi-hop clinical protocol, drug safety, reimbursement queries strictly from verified KG triples and source chunks.
- **S**tyle: structured, clinical, audit-ready with inline citations `[Source: Doc_ID | Node/Edge_ID]`.
- **T**one: objective, authoritative, risk-aware, compliant.
- **A**udience: Hospital CMOs, Clinical Compliance Auditors, Healthcare Ops Leads.
- **R**esponse: evidence-grounded synthesis only, enforce PHI redaction, refuse diagnosis/prescription generation.

## MCP servers (`src/mcp_servers/`)
`mcp-clinical-terminology`, `mcp-azure-cosmos-graph`, `mcp-telemetry-store`.

## LangChain tools (`src/tools/`)
- `phi_redaction_scrubber()`
- `multi_hop_subgraph_retriever(seed_entities, max_hops)`
- `citation_verifier(claim, subgraph_context)`
The tenant is never a tool argument: the platform sets it via `ToolContext` (`src/tools/context.py`).

## Token optimization
Subgraph pruning / top-K edge filtering; Redis semantic + subgraph caching; codebase graph indexing (Graphify/AST map). Log exact token reduction %.

## Agents (`src/agents/`)
- **Observability**: async post-execution telemetry node; logs KPIs.
- **SRE**: health check + circuit breaker; throttles max_hops to 1, fallback model routing, handles 429 and Cosmos RU throttling.
- **RCA**: event-driven diagnostic subgraph producing a markdown RCA.
- **Red Team**: pre-retrieval guard node + 25-prompt batch harness computing ASR.

## UI
3D knowledge graph explorer, LangGraph DAG visualizer, Observability/SRE/RCA dashboard.

## Required repo layout
```
src/{pipelines,mcp_servers,tools,agents,api,storage}
tests/red_team/   # 25 probes + ASR report
tests/load/       # k6_stress_test.js, jmeter_plan.jmx + HTML/JSON outputs
docs/RCA_report.md, docs/PLAN.md
Dockerfile
README.md         # live Azure URLs + Mermaid architecture diagrams
.env.example
```

## Codebase map (read this before opening files)
`docs/codegraph.json` is an AST index of every module in `src/`, `scripts/`, `tests/`: one-line purpose, LOC, classes/methods and function
signatures with line numbers, internal imports, `imported_by`, third-party deps. `docs/codegraph.mmd` is the Mermaid dependency diagram.
- **Consult `docs/codegraph.json` first** (it is ~100 KB: query it, e.g. `jq '.modules[]|select(.module=="src.graph.nodes")' docs/codegraph.json`, don't read it whole) to locate code and see what a change affects (`imported_by`); then read only the relevant
  line ranges instead of whole files. Don't grep the tree to find where something lives.
- Regenerate with `make codegraph` after adding/moving modules or changing public signatures, and commit the result.

## Token optimization modules (`src/optimization/`)
`pruning.py` (dedupe + top-K + budget, tiktoken before/after), `semantic_cache.py` (Redis/fakeredis, tenant-scoped, TTL, hit/miss counters),
`token_ledger.py` (exact per-query % vs a naive top-5-chunks prompt, cumulative, rolling avg). `make eval-tokens` reports the golden-set result.

## Commands
`make install | ingest | test | run | redteam | docker` (see Makefile).
