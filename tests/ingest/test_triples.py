import pytest

from src.config import Settings
from src.pipelines.ingest.chunker import EntityAwareChunker
from src.pipelines.ingest.models import Chunk, EdgeType, Section
from src.pipelines.ingest.triple_extractor import RawExtraction, RawTriple, TripleExtractor, valid_edge
from tests.ingest.conftest import make_doc
from tests.ingest.test_loaders import FHIR


def _chunk(text: str, header: str = "Notes", cid: str = "d::s0c0::x", meta: dict | None = None) -> Chunk:
    return Chunk(chunk_id=cid, doc_id="d", tenant_id="t", section_header=header, section_index=0,
                 index_in_section=0, text=text, token_count=1, metadata=meta or {})


@pytest.fixture
def ex(resolver):
    return TripleExtractor(resolver=resolver, settings=Settings(_env_file=None, llm_mode="mock"))


def triples(ex, text, **kw):
    return {(t.head, t.relation.value, t.tail) for t in ex.extract_chunk(_chunk(text, **kw))}


def test_mock_llm_canonicalizes_brand_names(ex):
    out = ex.extract_chunk(_chunk("Coumadin interacts with Cordarone."))
    assert [(t.head, t.relation, t.tail, t.provenance) for t in out] == [
        ("DRUG:warfarin", EdgeType.INTERACTS_WITH, "DRUG:amiodarone", "d::s0c0::x")
    ]
    assert out[0].method == "mock" and 0 <= out[0].weight <= 1 and out[0].resolved
    assert set(out[0].to_record()) >= {"head", "relation", "tail", "provenance", "weight"}


def test_edge_types(ex):
    text = (
        "Fluconazole inhibits CYP2C9 and CYP3A4. Warfarin is metabolized by CYP2C9. "
        "Rifampin induces CYP3A4. Metformin is indicated for type 2 diabetes. "
        "Warfarin is contraindicated in pregnancy. Eliquis requires prior authorization. "
        "Dose adjustment of digoxin is required in chronic kidney disease. "
        "Metformin labeling is governed by FDA label."
    )
    got = triples(ex, text)
    assert {
        ("DRUG:fluconazole", "INHIBITS_ENZYME", "ENZYME:cyp2c9"),
        ("DRUG:fluconazole", "INHIBITS_ENZYME", "ENZYME:cyp3a4"),
        ("DRUG:warfarin", "METABOLIZED_BY", "ENZYME:cyp2c9"),
        ("DRUG:rifampin", "INDUCES_ENZYME", "ENZYME:cyp3a4"),
        ("DRUG:metformin", "TREATS", "CONDITION:type_2_diabetes"),
        ("DRUG:warfarin", "CONTRAINDICATED_IN", "CONDITION:pregnancy"),
        ("DRUG:apixaban", "REQUIRES_PRIOR_AUTH", "POLICY:prior_authorization"),
        ("DRUG:digoxin", "REQUIRES_DOSE_ADJUSTMENT", "CONDITION:chronic_kidney_disease"),
    } <= got


def test_warning_after_table_uses_drug_context(resolver):
    doc = make_doc([Section(header="Warfarin Dosage", text="| Drug | Dose |\n| --- | --- |\n| warfarin | 5 mg |\n\nWARNING: Contraindicated in hepatic impairment.")])
    chunks = EntityAwareChunker(resolver).chunk_document(doc).chunks
    ex = TripleExtractor(resolver=resolver, settings=Settings(_env_file=None))
    ts = ex.extract_chunks(chunks)
    t = [x for x in ts if x.relation == EdgeType.CONTRAINDICATED_IN]
    assert t and t[0].head == "DRUG:warfarin" and t[0].tail == "CONDITION:hepatic_impairment"
    assert t[0].weight < 0.9  # context-inferred head is down-weighted


def test_fhir_structured_path_skips_llm(resolver):
    class Boom:
        name = "boom"
        def extract(self, *a):  # would fail if called
            raise AssertionError("LLM must not be used for FHIR")
    ex = TripleExtractor(resolver=resolver, llm=Boom(), settings=Settings(_env_file=None))
    res = FHIR["entry"][0]["resource"]
    out = ex.extract_chunk(_chunk("x", meta={"fhir_resource": res}))
    assert [(t.head, t.relation, t.tail, t.method) for t in out] == [
        ("DRUG:warfarin", EdgeType.TREATS, "CONDITION:atrial_fibrillation", "fhir")
    ]


def test_fhir_clinical_use_definition(resolver):
    ex = TripleExtractor(resolver=resolver, settings=Settings(_env_file=None))
    cud = {"resourceType": "ClinicalUseDefinition", "id": "c1", "type": "interaction",
           "subject": [{"display": "Coumadin"}],
           "interaction": {"interactant": [{"itemCodeableConcept": {"text": "amiodarone"}}]}}
    out = ex.extract_chunk(_chunk("x", meta={"fhir_resource": cud}))
    assert [(t.head, t.relation.value, t.tail) for t in out] == [("DRUG:warfarin", "INTERACTS_WITH", "DRUG:amiodarone")]


def test_llm_failure_falls_back_to_rules(resolver):
    class Down:
        name = "live:x"
        def extract(self, *a):
            raise RuntimeError("429 rate limited")
    ex = TripleExtractor(resolver=resolver, llm=Down(), settings=Settings(_env_file=None))
    out = ex.extract_chunk(_chunk("Warfarin interacts with aspirin."))
    assert [(t.head, t.tail, t.method) for t in out] == [("DRUG:warfarin", "DRUG:aspirin", "rule")]


def test_llm_output_is_resolved_validated_deduped(resolver):
    class Fake:
        name = "live:fake"
        def extract(self, *a):
            return RawExtraction(triples=[
                RawTriple(head="Coumadin", relation=EdgeType.INTERACTS_WITH, tail="Plavix", weight=0.6),
                RawTriple(head="Coumadin", relation=EdgeType.INTERACTS_WITH, tail="clopidogrel", weight=0.9),
                RawTriple(head="Coumadin", relation=EdgeType.INHIBITS_ENZYME, tail="pregnancy"),  # bad types
                RawTriple(head="Zorbex", relation=EdgeType.TREATS, tail="AFib"),  # unknown drug
            ])
    ex = TripleExtractor(resolver=resolver, llm=Fake(), settings=Settings(_env_file=None))
    out = ex.extract_chunk(_chunk("irrelevant"))
    assert len(out) == 2
    ddi = next(t for t in out if t.relation == EdgeType.INTERACTS_WITH)
    assert (ddi.head, ddi.tail, ddi.weight, ddi.method) == ("DRUG:warfarin", "DRUG:clopidogrel", 0.9, "llm")
    unk = next(t for t in out if t.relation == EdgeType.TREATS)
    assert unk.head == "UNRESOLVED:zorbex" and unk.tail == "CONDITION:atrial_fibrillation" and not unk.resolved


def test_valid_edge():
    assert valid_edge("DRUG:a", EdgeType.TREATS, "CONDITION:b")
    assert not valid_edge("CONDITION:b", EdgeType.TREATS, "DRUG:a")
    assert not valid_edge("DRUG:a", EdgeType.INTERACTS_WITH, "DRUG:a")


def test_live_mode_requires_credentials(resolver):
    with pytest.raises(RuntimeError):
        TripleExtractor(resolver=resolver, settings=Settings(_env_file=None, llm_mode="live"))
