import pytest

from src.agents.sre_agent import SREAgent
from src.config import Settings
from src.graph.services import RepoTelemetrySink, Services
from src.mcp_servers.telemetry_store import TelemetryRepo
from src.pipelines.index import HybridRetriever
from src.storage.cosmos import InMemoryDocumentStore
from tests.index.conftest import corpus_state, embedder  # noqa: F401  (session fixtures)


class FakeClock:
    """Monotonic clock the tests advance by hand (cooldowns without sleeping)."""
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


def make_settings(**kw) -> Settings:
    base = dict(embedding_mode="hash", chaos_enabled=True, sre_min_samples=3, sre_p95_warn_ms=200.0, sre_p95_open_ms=400.0,
                sre_open_cooldown_s=30.0, sre_half_open_probes=2, sre_window_s=60.0)
    return Settings(_env_file=None, **{**base, **kw})


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def make_services(corpus_state, clock):  # noqa: F811
    """factory(**settings) -> (Services, SREAgent, TelemetryRepo): real SRE agent on a fake clock, in-memory Cosmos stand-in."""
    state, _, emb = corpus_state

    def factory(**kw):
        s = make_settings(**kw)
        repo = TelemetryRepo(InMemoryDocumentStore())
        sre = SREAgent(s, clock=clock)
        sv = Services.build(HybridRetriever(state, emb, settings=s), s, telemetry=RepoTelemetrySink(repo), sre=sre)
        return sv, sre, repo
    return factory
