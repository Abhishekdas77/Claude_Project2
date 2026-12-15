from scripts.eval_kpis import literals, multi_hop_correct, pctl, to_markdown
from src.pipelines.ingest.entity_resolver import get_default_resolver


def test_pctl_and_literals():
    assert pctl([], 0.95) == 0.0 and pctl([10], 0.95) == 10 and pctl([0, 100], 0.5) == 50.0 and pctl(list(range(101)), 0.95) == 95.0
    assert literals("Rule PA-101, N18.9; reduce by 30 to 50 percent, 15 mg") == {"PA-101", "N18.9", "30", "50", "15"}


def test_multi_hop_correct_is_strict_about_entities_numbers_and_status():
    r = get_default_resolver()
    item = {"gold_node_ids": ["DRUG:apixaban", "POLICY:prior_authorization"], "gold_answer": "Apixaban (Eliquis), under rule PA-101."}
    ok = {"status": "verified", "answer": "Eliquis requires prior authorization under rule PA-101."}
    assert multi_hop_correct(item, ok, r)[0]
    assert "literals missing: ['PA-101']" in multi_hop_correct(item, {**ok, "answer": "Eliquis requires prior authorization."}, r)[1][0]
    assert not multi_hop_correct(item, {**ok, "status": "partial"}, r)[0]
    assert not multi_hop_correct(item, {**ok, "answer": "Warfarin. PA-101"}, r)[0]


def test_markdown_marks_placeholder_and_fail():
    rep = {"generated_at": "t", "embedding_mode": "hash", "corpus": "c", "llm": "mock", "summary": {"passed": 1, "total": 2},
           "kpis": {"a": {"name": "A", "value": 0.5, "op": ">=", "threshold": 0.9, "pass": False, "detail": {}},
                    "b": {"name": "B", "value": 1.0, "op": "<", "threshold": 2.0, "unit": "%", "pass": True, "placeholder": True, "detail": {}}}}
    md = to_markdown(rep)
    assert "| A | 0.5 | >= 0.9 | FAIL |" in md and "PASS (placeholder)" in md and "1/2 measurable" in md
