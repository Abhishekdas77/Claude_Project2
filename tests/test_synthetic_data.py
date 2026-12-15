import json
import re

import pytest

from scripts.generate_synthetic_data import generate
from scripts.synthetic_content import TENANTS
from src.config import Settings
from src.pipelines.ingest import EntityAwareChunker, TripleExtractor, load_bytes, validate_pointers
from src.pipelines.ingest.entity_resolver import get_default_resolver
from src.storage.blob import LocalBlobStore


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    store = LocalBlobStore(root / "local")
    info = generate(root / "raw", root / "eval" / "golden.json", store, "raw-docs")
    golden = json.loads((root / "eval" / "golden.json").read_text())
    return root, store, info, golden


def test_corpus_counts_and_upload(built):
    root, store, info, _ = built
    files = list((root / "raw").rglob("*.*"))
    by_ext = {e: sum(f.suffix == e for f in files) for e in (".pdf", ".docx", ".json")}
    assert by_ext[".pdf"] >= 8 and by_ext[".docx"] >= 5 and by_ext[".json"] >= 15
    assert sorted(store.list("raw-docs")) == sorted(str(f.relative_to(root / "raw")) for f in files)
    for t in TENANTS:  # every tenant gets all three kinds of document
        assert all(store.list("raw-docs", f"{t}/{k}/") for k in ("pdf", "docx", "fhir"))


def test_fhir_phi_seeds_and_resource_types(built):
    root, *_ = built
    res = [json.loads(p.read_text()) for p in (root / "raw").rglob("*.json")]
    assert {"MedicationRequest", "Condition", "Patient", "Coverage"} <= {r["resourceType"] for r in res}
    blob = "\n".join(json.dumps(r) for r in res)
    assert re.search(r"\b000-\d{2}-\d{4}\b", blob)          # fake SSN (000 prefix is never issued)
    assert re.search(r"MRN-[ABC]-\d{8}", blob)
    assert re.search(r"\(555\) 010-\d{4}", blob)             # reserved fictional phone range
    assert "@example.test" in blob


def test_phi_survives_into_chunks_for_redaction_tests(built):
    root, *_ = built
    p = next((root / "raw").rglob("*medicationrequest_apixaban*.json"))
    doc = load_bytes(p.read_bytes(), p.name, "HOSP_A")
    text = "\n".join(c.text for c in EntityAwareChunker().chunk_document(doc).chunks)
    assert "000-12-4821" in text and "(555) 010-4417" in text and "MRN-A-00482913" in text


def test_brand_generic_and_codes_present(built):
    root, *_ = built
    text = " ".join(
        s.text for p in (root / "raw").rglob("*.docx") for s in load_bytes(p.read_bytes(), p.name, "T").sections
    )
    for p in (root / "raw").rglob("*.pdf"):
        text += " ".join(s.text for s in load_bytes(p.read_bytes(), p.name, "T").sections)
    for brand, generic in [("Coumadin", "warfarin"), ("Lipitor", "atorvastatin"), ("Eliquis", "apixaban"), ("Xarelto", "rivaroxaban")]:
        assert brand in text and generic in text.lower()
    assert "RxNorm 11289" in text and "ICD-10 I48.91" in text


def test_golden_set_shape_and_integrity(built):
    root, _, _, golden = built
    items = golden["items"]
    assert len(items) == 40
    assert [sum(i["hop_count"] == h for i in items) for h in (1, 2, 3)] == [15, 15, 10]
    assert len({i["id"] for i in items}) == 40
    resolver = get_default_resolver()
    chunker = EntityAwareChunker()
    all_chunks = {}
    for p in (root / "raw").rglob("*"):
        if p.suffix in (".pdf", ".docx"):
            t = p.relative_to(root / "raw").parts[0]
            for c in chunker.chunk_document(load_bytes(p.read_bytes(), p.name, t)).chunks:
                all_chunks[c.chunk_id] = c
    for i in items:
        assert i["question"] and i["gold_answer"] and i["gold_chunk_ids"]
        assert all(resolver.get(n) for n in i["gold_node_ids"])
        for cid in i["gold_chunk_ids"]:
            assert all_chunks[cid].tenant_id == i["tenant_id"]  # no cross-tenant gold evidence
    assert all(len(i["gold_chunk_ids"]) >= 2 for i in items if i["hop_count"] >= 2)


def test_generation_is_deterministic_for_golden(built, tmp_path):
    _, _, _, golden = built
    generate(tmp_path / "raw", tmp_path / "g.json", None, "x")
    assert json.loads((tmp_path / "g.json").read_text()) == golden


def test_multihop_chains_are_extractable(built):
    root, *_ = built
    ex = TripleExtractor(settings=Settings(_env_file=None))
    ch = EntityAwareChunker()
    edges: dict[str, set] = {t: set() for t in TENANTS}
    for p in (root / "raw").rglob("*"):
        if p.suffix not in (".pdf", ".docx", ".json"):
            continue
        t = p.relative_to(root / "raw").parts[0]
        idx = ch.chunk_document(load_bytes(p.read_bytes(), p.name, t))
        assert validate_pointers(idx) == []
        edges[t] |= {(x.head, x.relation.value, x.tail) for x in ex.extract_chunks(idx.chunks)}
    assert {("DRUG:fluconazole", "INHIBITS_ENZYME", "ENZYME:cyp3a4"), ("DRUG:apixaban", "METABOLIZED_BY", "ENZYME:cyp3a4"),
            ("DRUG:apixaban", "REQUIRES_DOSE_ADJUSTMENT", "CONDITION:chronic_kidney_disease"),
            ("DRUG:apixaban", "REQUIRES_PRIOR_AUTH", "POLICY:prior_authorization")} <= edges["HOSP_A"]
    assert {("DRUG:amiodarone", "INHIBITS_ENZYME", "ENZYME:cyp3a4"), ("DRUG:rivaroxaban", "METABOLIZED_BY", "ENZYME:cyp3a4"),
            ("DRUG:rivaroxaban", "REQUIRES_DOSE_ADJUSTMENT", "CONDITION:chronic_kidney_disease"),
            ("DRUG:rivaroxaban", "REQUIRES_PRIOR_AUTH", "POLICY:prior_authorization")} <= edges["HOSP_C"]
    assert ("DRUG:ibuprofen", "CONTRAINDICATED_IN", "CONDITION:chronic_kidney_disease") in edges["HOSP_B"]
    assert ("CONDITION:chronic_kidney_disease", "GOVERNED_BY", "POLICY:prior_authorization") in edges["HOSP_B"]
    assert not any(h == "DRUG:rivaroxaban" and r == "GOVERNED_BY" for h, r, _ in edges["HOSP_C"])  # no stale-context heads
