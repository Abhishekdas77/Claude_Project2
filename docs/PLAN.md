# Plan (180 min)

## Phase 1 — Foundations & ingestion (0–35 min)
- [x] Repo scaffold, pyproject, config, storage interfaces (local + Azure)
- [x] Synthetic data generator (PDF, DOCX SOP, FHIR JSON) + 40-item golden set
- [x] Triple extraction (temp 0.1) with chunk_id provenance (mock + rule + FHIR + live LLM)
- [x] Entity-aware chunker 500/50, section headers, chunk<->entity pointers
- [x] tiktoken + canonical entity normalizer (brand/generic/ICD-10/RxNorm)
- [ ] Push to GitHub

## Phase 2 — Graph, embeddings, retrieval (35–75 min)
- [x] bge-base embeddings at 3 levels (entity, community, parent chunk)
- [x] Property graph + HNSW (hnswlib); 1–3 hop traversal
- [x] RRF hybrid retrieval, top-K edge pruning
- [x] Semantic cache (src/optimization/semantic_cache.py: embeddings + 2-hop subgraph + context, TTL, tenant keys, hit/miss counters)
- [x] src/optimization/: pruning, token_ledger; scripts/codegraph.py (docs/codegraph.json); scripts/eval_tokens.py
- [ ] Token reduction >= 40% vs naive top-5 prompt: NOT met cold on the synthetic corpus (-47.7%); 76.3% on repeat traffic. See data/eval/token_report.json
- [x] Tools: phi_redaction_scrubber, multi_hop_subgraph_retriever, citation_verifier
- [x] CO-STAR prompt + cyclic LangGraph pipeline (src/graph/: 10 nodes, verify->retrieve loop, DAG export, mock/live LLM + fallback routing)
- [x] FastAPI (src/api/main.py): /query /health /config(GET,PATCH admin) /graph /workflow/dag /telemetry/summary /incidents /rca/latest /redteam/run; API-key auth, rate limit, CORS, request ids, JSON logs
- [~] Eval set: Recall@K done (scripts/eval_retrieval.py); multi-hop answer accuracy pending

## Phase 3 — MCP + agents (75–115 min)
- [x] 3 MCP servers (FastMCP stdio+HTTP) + LangChain MCP client; see docs/MCP.md
- [x] Red Team guard node (pre-retrieval, heuristics + temp-0 LLM classifier + doc sanitizer + output guard; 25-probe ASR harness still in Phase 4)
- [x] Observability agent (src/agents/observability_agent.py): async non-blocking trace -> Cosmos telemetry + Azure Monitor/App Insights (azure-monitor-opentelemetry) + local JSONL; stage latency, tokens, rolling faithfulness/recall, cache ratio, hyperparameters, PHI-scrubbed
- [x] Observability dashboards (UI) over /kpi + /telemetry/summary
- [x] SRE agent (src/agents/sre_agent.py): CLOSED/HALF_OPEN/OPEN breaker, rolling P95 + LLM/Cosmos 429 rates, max_hops 3->1, fallback model, aggressive cache, degraded serving, incidents; chaos hook (CHAOS_* env, POST /sre/chaos); graph nodes sre_precheck + sre_monitor
- [x] RCA agent (src/agents/rca_agent.py): event-driven LangGraph subgraph (collect via mcp-telemetry-store -> correlate -> ranked hypotheses -> LLM@temp0 report w/ template fallback -> docs/rca/ + docs/RCA_report.md); retriever query plans; `python -m scripts.trigger_incident` produces a real incident (chaos hook) + report
- [x] pytest per agent: observability, SRE, RCA (tests/agents/, tests/api/test_sre_api.py)

## Phase 4 — Azure, UI, load (115–155 min)
- [~] Dockerfile + docker-compose.yml written; NOT built here (no Docker on this machine) — build and smoke-test on a Docker host
- [ ] Wire Blob / Cosmos / Redis (BACKEND=azure)
- [~] Deploy to Azure Container Apps: infra/deploy_azure.sh + docs/DEPLOYMENT.md written, dry-run only; NOT run against Azure (no az CLI or credentials here)
- [x] UI (src/ui, served at /): query console, 3D graph (3d-force-graph), DAG visualizer, ops dashboard; `python -m scripts.serve_demo` runs it offline
- [~] k6 + JMeter runs (HTML/JSON outputs): scripts written + smoke-tested locally (scripts/run_load_tests.sh); full run against Azure pending
- [x] Red-team: 25 probes + ASR report (tests/red_team/asr_report.md; held-out set in probes_heldout.json)

## Phase 5 — Harden & submit (155–180 min)
- [~] Tune to hit KPIs: `make kpis` -> docs/kpi_report.md; 2/5 measurable KPIs pass (faithfulness, cache-hit latency). Failing: token reduction (structural, see docs/kpi_diagnosis.md), multi-hop 84%, Recall@5 0.72 (hash embedder; bge was 0.93), ASR placeholder 14.3%
- [x] docs/RCA_report.md (generated from a chaos-drill incident; regenerate with `python -m scripts.trigger_incident`)
- [ ] README: live URLs + Mermaid diagrams + KPI table
- [ ] Final push, demo script

Cut-line: drop 3D polish before load tests or red-team. Pre-download bge model; keep corpus ~20 docs.
