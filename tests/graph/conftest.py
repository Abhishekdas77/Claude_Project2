import json
from pathlib import Path

import pytest

from src.graph.services import Services
from src.pipelines.index import HybridRetriever
from tests.index.conftest import SETTINGS, corpus_state, embedder  # noqa: F401  (session fixtures: synthetic corpus, hash embedder)

GOLDEN = json.loads((Path(__file__).resolve().parents[2] / "data" / "eval" / "golden_set.json").read_text())["items"]


@pytest.fixture(scope="session")
def retriever(corpus_state):  # noqa: F811
    state, _, emb = corpus_state
    return HybridRetriever(state, emb, settings=SETTINGS)


@pytest.fixture
def services(retriever):
    """Fresh Services per test (own fakeredis cache, mock LLM, no-op SRE)."""
    return Services.build(retriever, SETTINGS)
