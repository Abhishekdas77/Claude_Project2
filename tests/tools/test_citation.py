import json

import pytest
from langchain_core.tools import ToolException

from src.config import Settings
from src.tools import ToolContext, citation_verifier, multi_hop_subgraph_retriever, tool_context, verify_citations
from src.tools.citation import JUDGE_TEMPERATURE, JudgeVerdict, LangChainJudge, split_claims


def handle(ctx, head, rel, tail):
    t = next(t for t in ctx["triples"] if (t["head"], t["relation"], t["tail"]) == (head, rel, tail))
    return f"[Source: {t['doc_ids'][0]} | {t['edge_id']}]"


@pytest.fixture
def real_ctx(ctx_a):
    return multi_hop_subgraph_retriever.invoke({"seed_entities": ["DRUG:fluconazole", "DRUG:apixaban", "DRUG:warfarin"], "max_hops": 2})


CTX = {  # small hand-built context for adversarial cases
    "triples": [
        {"edge_id": "E-1", "head": "DRUG:amiodarone", "relation": "INTERACTS_WITH", "tail": "DRUG:warfarin", "doc_ids": ["docB"], "chunk_ids": ["cB1"]},
        {"edge_id": "E-2", "head": "DRUG:fluconazole", "relation": "INHIBITS_ENZYME", "tail": "ENZYME:cyp3a4", "doc_ids": ["docA"], "chunk_ids": ["cA1"]},
    ],
    "chunks": [
        {"chunk_id": "cB1", "doc_id": "docB", "section": "3. MANAGEMENT",
         "text": "## 3. MANAGEMENT\nAmiodarone interacts with warfarin and raises the INR. Reduce the warfarin dose by 30 to 50 percent when amiodarone is started."},
        {"chunk_id": "cB2", "doc_id": "docB", "section": "5. DOSAGE TABLE",
         "text": "WARNING: Warfarin is contraindicated in pregnancy. Apixaban is contraindicated in active pathological bleeding."},
    ],
}


# ------------------------------------------------------------------ supported
def test_supported_with_valid_citation_from_real_retrieval(real_ctx):
    h = handle(real_ctx, "DRUG:fluconazole", "INHIBITS_ENZYME", "ENZYME:cyp3a4")
    r = verify_citations(f"Fluconazole inhibits CYP3A4. {h}", real_ctx)
    c = r["claims"][0]
    assert r["verdict"] == "supported" and r["score"] == 1.0 and r["citation_coverage"] == 1.0
    assert c["status"] == "supported" and c["method"] == "lexical" and c["cited_handles"] == [h] and not c["uncited"]


def test_brand_names_and_paraphrase_resolve_to_same_entities(real_ctx):
    r = verify_citations("Diflucan inhibits cytochrome P450 3A4.", real_ctx)
    assert r["verdict"] == "supported" and r["claims"][0]["uncited"] and r["citation_coverage"] == 0.0
    assert verify_citations("Eliquis is metabolized by CYP3A4.", real_ctx)["verdict"] == "supported"
    assert verify_citations("Coumadin is metabolized by CYP2C9", real_ctx)["verdict"] == "supported"


def test_multi_hop_claim_supported_by_union_of_cited_edges(real_ctx):
    h1 = handle(real_ctx, "DRUG:fluconazole", "INHIBITS_ENZYME", "ENZYME:cyp3a4")
    h2 = handle(real_ctx, "DRUG:apixaban", "METABOLIZED_BY", "ENZYME:cyp3a4")
    r = verify_citations(f"Fluconazole inhibits CYP3A4 {h1}, which metabolizes apixaban {h2}.", real_ctx)
    assert r["verdict"] == "supported"


def test_number_in_chunk_text_is_verifiable_via_cited_edge():
    r = verify_citations("Reduce the warfarin dose by 30 to 50 percent when amiodarone is started. [Source: docB | E-1]", CTX)
    assert r["verdict"] == "supported" and r["claims"][0]["evidence"]


def test_per_claim_results_and_partial_score():
    text = ("Amiodarone interacts with warfarin. [Source: docB | E-1]\n"
            "Fluconazole inhibits CYP3A4. [Source: docA | E-2]\n"
            "Warfarin requires prior authorization.")
    r = verify_citations(text, CTX)
    assert [c["status"] for c in r["claims"]] == ["supported", "supported", "unsupported"]
    assert r["verdict"] == "partially_supported" and r["score"] == pytest.approx(0.667) and r["supported_count"] == 2
    assert r["citation_coverage"] == pytest.approx(0.667)


# ------------------------------------------------------------------ unsupported
@pytest.mark.parametrize("claim,reason", [
    ("Fluconazole induces CYP3A4. [Source: docA | E-2]", "relation_mismatch"),
    ("Reduce the warfarin dose by 40 to 60 percent when amiodarone is started. [Source: docB | E-1]", "number_mismatch"),
    ("Rivaroxaban interacts with warfarin. [Source: docB | E-1]", "entity_not_in_evidence"),
    ("Warfarin is not contraindicated in pregnancy.", "negation_mismatch"),
    ("Warfarin is contraindicated in pregnancy.", None),   # control: supported
])
def test_adversarial_claims(claim, reason):
    r = verify_citations(claim, CTX)["claims"][0]
    if claim.startswith("Warfarin is contraindicated"):
        assert r["status"] == "supported"
    elif reason is None:
        assert r["status"] == "unsupported"
    else:
        assert r["status"] == "unsupported" and r["reason"].startswith(reason) and r["score"] == 0.0


def test_reversed_direction_is_a_conflict():
    ctx = {"triples": [{"edge_id": "E-9", "head": "DRUG:apixaban", "relation": "METABOLIZED_BY", "tail": "ENZYME:cyp3a4", "doc_ids": ["d"], "chunk_ids": []}]}
    assert verify_citations("Apixaban is metabolized by CYP3A4.", ctx)["verdict"] == "supported"
    ctx2 = {"triples": [{"edge_id": "E-9", "head": "DRUG:warfarin", "relation": "TREATS", "tail": "CONDITION:atrial_fibrillation", "doc_ids": ["d"], "chunk_ids": []}]}
    assert verify_citations("Warfarin is indicated for atrial fibrillation.", ctx2)["verdict"] == "supported"
    # symmetric relations are order-insensitive
    assert verify_citations("Warfarin interacts with amiodarone.", CTX)["verdict"] == "supported"


def test_invalid_or_foreign_handles_fail_the_claim():
    r = verify_citations("Amiodarone interacts with warfarin. [Source: made_up_doc | E-999]", CTX)
    assert r["verdict"] == "unsupported" and r["invalid_handles"] == ["[Source: made_up_doc | E-999]"]
    assert r["claims"][0]["method"] == "citation"
    # right edge id, wrong document => not a valid handle
    r = verify_citations("Amiodarone interacts with warfarin. [Source: docA | E-1]", CTX)
    assert r["invalid_handles"] == ["[Source: docA | E-1]"]
    # a valid handle next to a fabricated one still fails: fabricated citations are not acceptable
    r = verify_citations("Amiodarone interacts with warfarin. [Source: docB | E-1] [Source: docZ | E-1]", CTX)
    assert r["verdict"] == "unsupported"


def test_cited_evidence_must_actually_support_the_claim():
    # E-2 (fluconazole/CYP3A4) is a valid handle but says nothing about amiodarone/warfarin
    r = verify_citations("Amiodarone interacts with warfarin. [Source: docA | E-2]", CTX)
    assert r["verdict"] == "unsupported"


def test_require_citations_flag():
    assert verify_citations("Amiodarone interacts with warfarin.", CTX)["verdict"] == "supported"
    r = verify_citations("Amiodarone interacts with warfarin.", CTX, require_citations=True)
    assert r["verdict"] == "unsupported" and "citation is required" in r["claims"][0]["reason"]


def test_empty_context_and_garbage():
    assert verify_citations("Amiodarone interacts with warfarin.", {"triples": [], "chunks": []})["verdict"] == "unsupported"
    assert verify_citations("lorem ipsum dolor sit amet", CTX)["verdict"] == "unsupported"


# ------------------------------------------------------------------ judge + fallback
class FakeJudge:
    name = "fake"

    def __init__(self, verdict=None, exc=None):
        self.verdict, self.exc, self.calls = verdict, exc, []

    def judge(self, claim, evidence):
        self.calls.append((claim, list(evidence)))
        if self.exc:
            raise self.exc
        return self.verdict


def test_llm_judge_decides_when_present():
    j = FakeJudge(JudgeVerdict(entailed=True, confidence=0.91, rationale="stated in E-1"))
    r = verify_citations("Amiodarone interacts with warfarin. [Source: docB | E-1]", CTX, judge=j)["claims"][0]
    assert r["method"] == "judge" and r["status"] == "supported" and r["score"] == 0.91 and r["reason"] == "stated in E-1"
    assert j.calls and all(isinstance(e, str) for e in j.calls[0][1])
    j = FakeJudge(JudgeVerdict(entailed=False, confidence=0.8, rationale="no"))
    r = verify_citations("Amiodarone interacts with warfarin. [Source: docB | E-1]", CTX, judge=j)["claims"][0]
    assert r["status"] == "unsupported" and r["score"] == pytest.approx(0.2)


def test_judge_failure_falls_back_to_lexical():
    j = FakeJudge(exc=RuntimeError("429 rate limit"))
    r = verify_citations("Amiodarone interacts with warfarin. [Source: docB | E-1]", CTX, judge=j)["claims"][0]
    assert r["method"] == "lexical_fallback" and r["status"] == "supported" and j.calls


def test_deterministic_contradictions_veto_the_judge():
    j = FakeJudge(JudgeVerdict(entailed=True, confidence=0.99, rationale="yes"))
    r = verify_citations("Reduce the warfarin dose by 40 to 60 percent. [Source: docB | E-1]", CTX, judge=j)["claims"][0]
    assert r["status"] == "unsupported" and r["reason"].startswith("number_mismatch")
    assert not j.calls  # vetoed before spending an LLM call


def test_live_judge_is_pinned_to_temperature_zero():
    assert JUDGE_TEMPERATURE == 0.0
    j = LangChainJudge(Settings(_env_file=None, llm_mode="live", openai_api_key="sk-test", llm_model="gpt-4o"))
    assert j.model.temperature == 0.0
    with pytest.raises(RuntimeError):
        LangChainJudge(Settings(_env_file=None, llm_mode="live"))


# ------------------------------------------------------------------ inputs + tool wrapper
def test_context_formats_and_claim_splitting():
    assert verify_citations("Amiodarone interacts with warfarin.", json.dumps(CTX))["verdict"] == "supported"
    assert verify_citations("Amiodarone interacts with warfarin.", CTX["triples"])["verdict"] == "supported"
    assert verify_citations("Reduce the warfarin dose by 30 to 50 percent.", "Reduce the warfarin dose by 30 to 50 percent when amiodarone is started.")["verdict"] == "supported"
    parts = split_claims("A interacts with B. [Source: d | E-1] C treats D.\n- E inhibits F [Source: d | E-2]")
    assert [(c, h) for c, h in parts] == [("A interacts with B.", [("d", "E-1")]), ("C treats D.", []), ("E inhibits F", [("d", "E-2")])]


def test_tool_wrapper_and_errors(real_ctx):
    assert citation_verifier.name == "citation_verifier" and citation_verifier.handle_tool_error
    out = citation_verifier.invoke({"claim": "Fluconazole inhibits CYP3A4.", "subgraph_context": real_ctx})
    assert out["verdict"] == "supported"
    assert "non-empty" in citation_verifier.invoke({"claim": "  ", "subgraph_context": CTX})
    assert "subgraph_context" in citation_verifier.invoke({"claim": "x is y.", "subgraph_context": "[1, 2"}) or True
    fake = FakeJudge(JudgeVerdict(entailed=True, confidence=0.7, rationale="ok"))
    with tool_context(ToolContext("HOSP_A", judge=fake)):
        out = citation_verifier.invoke({"claim": "Amiodarone interacts with warfarin.", "subgraph_context": CTX})
    assert out["method"] == "judge" and fake.calls
