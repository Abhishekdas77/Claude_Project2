import pytest

from tests.mcp.helpers import err, ok, open_session

MOD = "src.mcp_servers.clinical_terminology"


@pytest.mark.parametrize("kind", ["stdio", "http"])
async def test_every_tool_over_transport(kind, server_env):
    async with open_session(kind, MOD, server_env) as s:
        names = {t.name for t in (await s.list_tools()).tools}
        assert names == {"lookup_icd10", "lookup_rxnorm", "resolve_canonical_entity"}

        r = await ok(s, "lookup_icd10", query="I48.91")
        assert r["found"] and r["match"]["node_id"] == "CONDITION:atrial_fibrillation" and r["method"] == "code"
        assert (await ok(s, "lookup_icd10", query="AFib"))["match"]["code"] == "I48.91"
        cat = await ok(s, "lookup_icd10", query="I48")                      # category prefix -> candidates
        assert not cat["found"] and cat["candidates"][0]["code"] == "I48.91"
        assert not (await ok(s, "lookup_icd10", query="warfarin"))["found"]  # a drug is not an ICD-10 entry

        r = await ok(s, "lookup_rxnorm", query="Coumadin")
        assert r["match"]["node_id"] == "DRUG:warfarin" and r["match"]["code"] == "11289"
        assert (await ok(s, "lookup_rxnorm", query="RxNorm:11289"))["match"]["node_id"] == "DRUG:warfarin"
        assert (await ok(s, "lookup_rxnorm", query="warfrin"))["method"] == "fuzzy"
        assert not (await ok(s, "lookup_rxnorm", query="99999"))["found"]

        r = await ok(s, "resolve_canonical_entity", term="Jantoven")
        assert r["resolved"] and r["entity"]["node_id"] == "DRUG:warfarin"
        assert (await ok(s, "resolve_canonical_entity", term="CYP2C9"))["entity"]["node_id"] == "ENZYME:cyp2c9"
        r = await ok(s, "resolve_canonical_entity", term="Zorbexamab")
        assert not r["resolved"] and r["provisional_node_id"] == "UNRESOLVED:zorbexamab"


async def test_input_validation(server_env):
    async with open_session("stdio", MOD, server_env) as s:
        assert "non-empty" in await err(s, "lookup_icd10", query="   ")
        assert "exceeds" in await err(s, "resolve_canonical_entity", term="x" * 500)
