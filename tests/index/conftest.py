import pytest

from scripts.generate_synthetic_data import build_corpus
from src.config import Settings
from src.pipelines.index import build_index
from src.pipelines.index.embedder import HashEmbedder
from src.pipelines.ingest import load_bytes
from src.pipelines.ingest.models import Document, Section

SETTINGS = Settings(_env_file=None, embedding_mode="hash")


def mkdoc(tenant: str, doc_id: str, *sections: tuple[str, str]) -> Document:
    return Document(doc_id=doc_id, tenant_id=tenant, source_type="text", title=doc_id,
                    sections=[Section(header=h, text=t) for h, t in sections])


@pytest.fixture(scope="session")
def embedder():
    return HashEmbedder()


@pytest.fixture(scope="session")
def two_tenants(embedder):
    docs = {
        "TEN_A": [mkdoc("TEN_A", "a1",
                        ("Interactions", "Amiodarone inhibits CYP2C9. Warfarin is metabolized by CYP2C9. Amiodarone interacts with warfarin."),
                        ("Policy", "Warfarin is placed in Tier 1 at TEN_A. ALPHA-ONLY-MARKER-1234."))],
        "TEN_B": [mkdoc("TEN_B", "b1",
                        ("Interactions", "Rifampin induces CYP3A4. Atorvastatin is metabolized by CYP3A4. Rifampin interacts with atorvastatin."),
                        ("Policy", "Metformin requires prior authorization at TEN_B. BRAVO-ONLY-MARKER-9876."))],
    }
    state, stats = build_index(docs, SETTINGS, embedder=embedder)
    return state, stats, embedder


@pytest.fixture(scope="session")
def corpus_state(embedder):
    docs: dict[str, list[Document]] = {}
    for name, (_, data) in sorted(build_corpus().items()):
        t = name.split("/")[0]
        docs.setdefault(t, []).append(load_bytes(data, name.split("/")[-1], t))
    return build_index(docs, SETTINGS, embedder=embedder) + (embedder,)
