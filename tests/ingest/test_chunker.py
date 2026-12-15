import pytest

from src.pipelines.ingest.chunker import EntityAwareChunker, validate_pointers
from src.pipelines.ingest.models import Section
from src.pipelines.ingest.tokens import count_tokens, tail_tokens
from tests.ingest.conftest import long_text, make_doc

TABLE = (
    "| Drug | Indication | Starting dose |\n| --- | --- | --- |\n"
    + "\n".join(f"| warfarin | atrial fibrillation INR band {i} | {i}.5 mg daily |" for i in range(8))
)
WARNING = "WARNING: Contraindicated in hepatic impairment and pregnancy. Dose adjustment required in chronic kidney disease."


@pytest.fixture
def chunker(resolver):
    return EntityAwareChunker(resolver, chunk_size=500, chunk_overlap=50)


def test_chunk_sizes_and_overlap(chunker):
    doc = make_doc([Section(header="Warfarin Dosing", text=long_text(60))])
    chunks = chunker.chunk_document(doc).chunks
    assert len(chunks) > 3
    assert all(c.token_count <= 500 for c in chunks)
    assert all(c.token_count == count_tokens(c.text) for c in chunks)
    assert max(c.token_count for c in chunks) > 400  # actually filled, not tiny chunks
    for prev, cur in zip(chunks, chunks[1:]):
        assert 0 < cur.overlap_tokens <= 50
        body_prev = prev.text.split("\n", 1)[1]
        assert tail_tokens(body_prev, 50).strip()[-40:] in cur.text  # overlap text is carried over
    assert chunks[0].overlap_tokens == 0


def test_custom_sizes(resolver):
    c = EntityAwareChunker(resolver, chunk_size=120, chunk_overlap=20)
    chunks = c.chunk_document(make_doc([Section(header="H", text=long_text(20))])).chunks
    assert all(x.token_count <= 120 for x in chunks) and len(chunks) > 3
    with pytest.raises(ValueError):
        EntityAwareChunker(resolver, chunk_size=50, chunk_overlap=50)


def test_headers_preserved_and_sections_not_mixed(chunker):
    doc = make_doc([
        Section(header="Dosing", text=long_text(30), level=2),
        Section(header="Prior Authorization", text="Metformin XR requires prior authorization per CMS coverage policy."),
    ])
    chunks = chunker.chunk_document(doc).chunks
    for c in chunks:
        assert c.text.startswith(f"{'##' if c.section_header == 'Dosing' else '#'} {c.section_header}\n")
    assert {c.section_header for c in chunks} == {"Dosing", "Prior Authorization"}
    pa = [c for c in chunks if c.section_header == "Prior Authorization"]
    assert len(pa) == 1 and "Dosing" not in pa[0].text and pa[0].overlap_tokens == 0


def test_table_and_warning_stay_together(chunker):
    filler = long_text(14)  # ~ 400 tokens so the table cannot share the first chunk
    text = f"{filler}\n\n{TABLE}\n\n{WARNING}\n\nTrailing note about monitoring."
    chunks = chunker.chunk_document(make_doc([Section(header="Dosage", text=text)])).chunks
    with_table = [c for c in chunks if "| warfarin |" in c.text]
    assert len(with_table) == 1
    assert "Contraindicated in hepatic impairment" in with_table[0].text
    assert with_table[0].atomic and with_table[0].token_count <= 500


def test_warning_before_table_also_atomic(chunker):
    text = f"{long_text(14)}\n\n{WARNING}\n\n{TABLE}"
    chunks = chunker.chunk_document(make_doc([Section(header="Dosage", text=text)])).chunks
    t = [c for c in chunks if "| warfarin |" in c.text]
    assert len(t) == 1 and "Contraindicated in hepatic impairment" in t[0].text


def test_oversized_table_is_split_but_bounded(resolver):
    c = EntityAwareChunker(resolver, chunk_size=150, chunk_overlap=20)
    chunks = c.chunk_document(make_doc([Section(header="Dosage", text=f"{TABLE}\n\n{WARNING}")])).chunks
    assert len(chunks) > 1 and all(x.token_count <= 150 for x in chunks)
    assert "Contraindicated" in " ".join(x.text for x in chunks)


def test_pointer_integrity(chunker):
    docs = [
        make_doc([Section(header="A", text="Coumadin interacts with Cordarone in A-fib. " + long_text(25))], "d1"),
        make_doc([Section(header="B", text="Metformin is used to treat type 2 diabetes (E11.9).")], "d2"),
    ]
    idx = chunker.chunk_documents(docs)
    assert validate_pointers(idx) == []
    c0 = idx.chunks[0]
    assert {"DRUG:warfarin", "DRUG:amiodarone", "CONDITION:atrial_fibrillation"} <= set(c0.entity_ids)
    assert c0.chunk_id in idx.entity_to_chunks["DRUG:warfarin"]
    assert "DRUG:metformin" in idx.chunks[-1].entity_ids
    assert len({c.chunk_id for c in idx.chunks}) == len(idx.chunks)
    # tamper -> validator catches it
    idx.entity_to_chunks["DRUG:warfarin"].append("ghost")
    assert any("dangling" in e for e in validate_pointers(idx))
