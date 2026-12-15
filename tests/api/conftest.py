import httpx
import pytest
from pydantic import SecretStr

from src.api.main import create_app
from src.config import Settings
from src.graph.services import RepoTelemetrySink, Services
from src.mcp_servers.telemetry_store import TelemetryRepo
from src.pipelines.index import HybridRetriever
from src.storage.cosmos import InMemoryDocumentStore
from tests.index.conftest import corpus_state, embedder  # noqa: F401

ADMIN, USER_A, USER_B = "adm-" + "x" * 20, "usr-a-" + "y" * 20, "usr-b-" + "z" * 20
KEYS = f"ops={ADMIN}:admin:*,hospa={USER_A}:user:HOSP_A,hospb={USER_B}:user:HOSP_B"


def make_settings(**kw) -> Settings:
    return Settings(_env_file=None, embedding_mode="hash", api_keys=SecretStr(KEYS), **kw)


@pytest.fixture
def api(corpus_state):  # noqa: F811
    """(client, services, repo) with a private Settings object so PATCH /config can't leak into other tests."""
    state, _, emb = corpus_state
    s = make_settings()
    repo = TelemetryRepo(InMemoryDocumentStore())
    sv = Services.build(HybridRetriever(state, emb, settings=s), s, telemetry=RepoTelemetrySink(repo))
    app = create_app(services=sv, settings=s)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    return client, sv, repo


def H(key: str, **extra) -> dict[str, str]:
    return {"X-API-Key": key, **extra}
