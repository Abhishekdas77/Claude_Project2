import pytest

from src.pipelines.ingest.tokens import TokenBudget, count_tokens, reduction_pct, tail_tokens, truncate_to_tokens


def test_token_helpers():
    assert count_tokens("hello world") == 2
    long = "alpha beta gamma delta " * 100
    assert count_tokens(truncate_to_tokens(long, 50)) <= 50
    for n in (1, 7, 50):
        t = tail_tokens(long, n)
        assert count_tokens(t) <= n and long.rstrip().endswith(t)
    assert reduction_pct(1000, 550) == 45.0 and reduction_pct(0, 0) == 0.0


def test_token_budget():
    b = TokenBudget(10)
    assert b.fits("one two three") and b.consume("one two three") == 3 and b.remaining == 7
    with pytest.raises(ValueError):
        b.consume("word " * 50)
    assert TokenBudget(5).pack(["a b", "c d e f g h i j", "x y"]) == ["a b", "x y"]


@pytest.mark.parametrize(
    "mention",
    ["warfarin", "Coumadin", "COUMADIN 5 mg tablets", "Jantoven", "warfarin sodium", "RxNorm:11289", "RXCUI 11289", "11289", "Coumadn"],
)
def test_warfarin_variants_one_node(resolver, mention):
    assert resolver.resolve(mention).node_id == "DRUG:warfarin"


def test_coumadin_equals_warfarin(resolver):
    assert resolver.canonical_id("Coumadin") == resolver.canonical_id("warfarin") == "DRUG:warfarin"


@pytest.mark.parametrize("m", ["I48.91", "ICD-10 I48.91", "AFib", "atrial fibrillation", "AF"])
def test_condition_variants(resolver, m):
    assert resolver.resolve(m).node_id == "CONDITION:atrial_fibrillation"


def test_methods_and_unknown(resolver):
    assert resolver.resolve("11289").method == "code"
    assert resolver.resolve("Coumadin").method == "exact"
    assert resolver.resolve("Coumadn").method == "fuzzy"
    assert not resolver.resolve("xyzzyquux").resolved
    assert resolver.canonical_id("Mystery Drug").startswith("UNRESOLVED:")
    assert resolver.resolve("warfarine tablet").node_id == "DRUG:warfarin"
    assert resolver.resolve("metformin").node_id != resolver.resolve("warfarin").node_id


def test_find_entities(resolver):
    ids = resolver.entity_ids_in("Coumadin and Cordarone for A-fib (I48.91); CYP2C9 per FDA label. Overwarfarin.")
    assert ids == ["DRUG:warfarin", "DRUG:amiodarone", "CONDITION:atrial_fibrillation", "ENZYME:cyp2c9", "REGULATION:fda_label"]
