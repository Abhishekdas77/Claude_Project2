import pytest

from src.pipelines.index import HybridRetriever
from src.tools import ToolContext, tool_context
from tests.index.conftest import SETTINGS, corpus_state, embedder  # noqa: F401  (re-used session fixtures)


@pytest.fixture(scope="session")
def retriever(corpus_state):  # noqa: F811
    state, _, emb = corpus_state
    return HybridRetriever(state, emb, settings=SETTINGS)


@pytest.fixture
def ctx_a(retriever):
    with tool_context(ToolContext("HOSP_A", retriever=retriever, settings=SETTINGS)) as c:
        yield c
