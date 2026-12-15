PY ?= python
IMAGE ?= healthcare-graph-rag

data:
	$(PY) -m scripts.generate_synthetic_data

.PHONY: mcp data install ingest test run redteam docker compose-up

install:
	$(PY) -m pip install -e .

ingest:
	$(PY) -m scripts.ingest

test:
	$(PY) -m pytest -q

run:
	$(PY) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

redteam:
	$(PY) -m tests.red_team.run_red_team

docker:
	docker build -t $(IMAGE) .

compose-up:  ## needs API_KEYS in the environment or .env
	docker compose up --build

mcp:  ## run all three MCP servers over streamable HTTP (8101-8103)
	$(PY) -m src.mcp_servers.clinical_terminology --transport streamable-http --port 8101 & \
	$(PY) -m src.mcp_servers.cosmos_graph --transport streamable-http --port 8102 & \
	$(PY) -m src.mcp_servers.telemetry_store --transport streamable-http --port 8103 & wait

.PHONY: codegraph eval-tokens kpis
codegraph:  ## rebuild docs/codegraph.json + docs/codegraph.mmd
	$(PY) -m scripts.codegraph

eval-tokens:  ## golden-set prompt-token reduction (naive vs optimized); add ARGS=--tune
	$(PY) -m scripts.eval_tokens $(ARGS)

kpis:  ## all six KPIs on the golden set -> docs/kpi_report.{json,md}
	$(PY) -m scripts.eval_kpis $(ARGS)
