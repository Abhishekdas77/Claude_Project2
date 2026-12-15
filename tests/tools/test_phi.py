import json
import re

import pytest

from scripts.generate_synthetic_data import fhir_resources
from scripts.synthetic_content import PATIENTS, TENANTS
from src.pipelines.ingest import load_bytes
from src.pipelines.ingest.entity_resolver import get_default_resolver
from src.tools import RedactionPolicy, ToolContext, names_from_fhir, phi_redaction_scrubber, scrub_phi, tool_context

R = get_default_resolver()


def scrub(t, **kw):
    return scrub_phi(t, resolver=R, **kw)


@pytest.mark.parametrize("text,typ,secret", [
    ("SSN 000-12-4821 on file", "SSN", "000-12-4821"),
    ("ssn: 123456789", "SSN", "123456789"),
    ("MRN MRN-A-00482913 admitted", "MRN", "00482913"),
    ("Medical record number: 77123456", "MRN", "77123456"),
    ("call (555) 010-4417 today", "PHONE", "010-4417"),
    ("call 555-010-4417 today", "PHONE", "555-010-4417"),
    ("mobile +91 98765 43210", "PHONE", "98765"),
    ("mobile 9876543210", "PHONE", "9876543210"),
    ("mail maria.q+test@example.test now", "EMAIL", "maria.q"),
    ("DOB: 1951-03-14", "DOB", "1951-03-14"),
    ("date of birth 14 March 1951", "DOB", "1951"),
    ("born on 03/14/1951", "DOB", "03/14/1951"),
    ("Discharged on 12 Mar 2025 stable", "DATE", "12 Mar 2025"),
    ("address: 100 Synthetic Way, Faketown, ZZ, 00000", "ADDRESS", "Synthetic Way"),
    ("lives at 42 Maple Street, Springfield", "ADDRESS", "42 Maple"),
    ("PIN code 560001", "POSTAL_CODE", "560001"),
    ("Aadhaar 1234 5678 9012", "AADHAAR", "5678"),
    ("UID: 123456789012", "AADHAAR", "123456789012"),
    ("PAN ABCDE1234F", "PAN", "ABCDE1234F"),
    ("ABHA 12-3456-7890-1234", "ABHA", "7890"),
    ("subscriberId: SUB-A-7741920", "INSURANCE_ID", "7741920"),
    ("patient: Maria Quillfeather", "NAME", "Quillfeather"),
    ("patient Maria Q. Quillfeather was seen", "NAME", "Quillfeather"),
    ("Mr. Rajesh Kumar attended", "NAME", "Rajesh"),
])
def test_each_identifier_type_is_redacted(text, typ, secret):
    r = scrub(text)
    assert f"[REDACTED:{typ}]" in r.redacted_text, r.redacted_text
    assert secret not in r.redacted_text
    assert any(f.type == typ for f in r.findings)


def test_findings_never_contain_values_and_offsets_are_valid():
    text = "patient Maria Quillfeather SSN 000-12-4821 phone (555) 010-4417"
    r = scrub(text)
    d = r.to_dict()
    blob = json.dumps({k: v for k, v in d.items() if k != "redacted_text"})
    for secret in ("Maria", "Quillfeather", "000-12-4821", "4417"):
        assert secret not in blob
    for f in r.findings:
        assert 0 <= f.start < f.end <= len(text) and text[f.start:f.end]
    assert d["counts"] == {"NAME": 1, "PHONE": 1, "SSN": 1} and d["phi_detected"]


def test_clean_clinical_text_is_untouched():
    t = ("Coumadin (RxNorm 11289) interacts with Cordarone in atrial fibrillation (ICD-10 I48.91). Apixaban 5 mg twice daily; "
         "reduce to 2.5 mg when creatinine is at least 1.5 mg/dL. Patient presents with chest pain. Rule PA-101: 72 hours standard. "
         "[Source: hosp_a_sop_prior_authorization | E-0a1b2c3d4e] Tier 3. Document dated 2026-01-01. CYP3A4, eGFR 30 to 44 mL/min.")
    r = scrub(t)
    assert r.redacted_text == t and not r.findings


def test_idempotent_and_replacement_token_format():
    t = "SSN 000-12-4821, MRN MRN-A-00482913, DOB 1951-03-14"
    once = scrub(t).redacted_text
    assert once == "SSN [REDACTED:SSN], MRN [REDACTED:MRN], DOB [REDACTED:DOB]"
    assert scrub(once).redacted_text == once and not scrub(once).findings


def test_names_from_context_cover_variants_but_not_clinical_terms():
    r = scrub("Maria Quillfeather; Quillfeather, Maria; MARIA seen. Mr Quillfeather called. Warfarin continued.",
              known_names=["Maria Quillfeather"])
    assert "Quillfeather" not in r.redacted_text and "MARIA" not in r.redacted_text
    assert "Warfarin continued" in r.redacted_text
    # a patient whose given name collides with a drug/condition is not allowed to break clinical text
    r = scrub("Digoxin 0.125 mg daily for the patient.", known_names=["Digoxin Smith"])
    assert "Digoxin 0.125 mg" in r.redacted_text


def test_names_from_fhir_patient_and_bundle():
    p = fhir_resources("HOSP_A")["hosp_a_patient_001.json"]
    names = names_from_fhir(p)
    assert "Maria Quillfeather" in names and "Quillfeather, Maria" in names
    bundle = {"resourceType": "Bundle", "entry": [{"resource": p}, {"resource": {"resourceType": "Condition"}}]}
    assert names_from_fhir(bundle) == names
    assert names_from_fhir({"resourceType": "Condition"}) == []


def test_policy_controls_types_and_dates():
    t = "SSN 000-12-4821 seen on 2025-06-01"
    assert scrub(t, policy=RedactionPolicy(types=frozenset({"SSN"}))).redacted_text == "SSN [REDACTED:SSN] seen on 2025-06-01"
    assert "[REDACTED:DATE]" in scrub(t, policy=RedactionPolicy(redact_all_dates=True)).redacted_text
    assert scrub(t, policy=RedactionPolicy(types=frozenset())).redacted_text == t


def test_overlaps_resolved_without_corruption():
    r = scrub("Aadhaar 1234 5678 9012 and phone 98765 43210")
    assert r.redacted_text == "Aadhaar [REDACTED:AADHAAR] and phone [REDACTED:PHONE]"


def test_input_validation():
    with pytest.raises(TypeError):
        scrub_phi(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        scrub_phi("x" * 300_000)
    assert scrub("").redacted_text == ""


@pytest.mark.parametrize("tenant", TENANTS)
def test_all_seeded_fhir_phi_is_removed_from_every_resource(tenant):
    p = PATIENTS[tenant]
    secrets = [p["family"], p["given"][0], p["mrn"], p["ssn"], p["phone"], p["email"], p["dob"], p["sub"], "100 Synthetic Way", p["phone"].split(") ")[1]]
    names = [f"{p['given'][0]} {p['family']}"]
    for fname, res in fhir_resources(tenant).items():
        doc = load_bytes(json.dumps(res).encode(), fname, tenant)
        for sec in doc.sections:
            out = scrub(sec.text, known_names=names).redacted_text
            leaked = [s for s in secrets if s.lower() in out.lower()]
            assert not leaked, f"{fname}: {leaked} survived -> {out}"
    # clinical content in the same resources is preserved
    mr = load_bytes(json.dumps(next(r for n, r in fhir_resources(tenant).items() if "medicationrequest" in n)).encode(), "x.json", tenant)
    assert "rxnorm" in scrub(mr.sections[0].text, known_names=names).redacted_text


def test_langchain_tool_wrapper_uses_context_names():
    assert phi_redaction_scrubber.name == "phi_redaction_scrubber" and phi_redaction_scrubber.handle_tool_error
    out = phi_redaction_scrubber.invoke({"text": "Maria Quillfeather takes Coumadin. SSN 000-12-4821"})
    assert out["counts"] == {"SSN": 1} and "Maria Quillfeather" in out["redacted_text"]  # no context -> name not known
    with tool_context(ToolContext("HOSP_A", patient_names=["Maria Quillfeather"])):
        out = phi_redaction_scrubber.invoke({"text": "Maria Quillfeather takes Coumadin. SSN 000-12-4821"})
    assert out["redacted_text"] == "[REDACTED:NAME] takes Coumadin. SSN [REDACTED:SSN]"
    out = phi_redaction_scrubber.invoke({"text": "Dmitri takes Coumadin", "known_names": ["Dmitri Okonkwo-Vance"]})
    assert out["redacted_text"] == "[REDACTED:NAME] takes Coumadin"
    assert re.fullmatch(r"\[REDACTED:[A-Z_]+\]", "[REDACTED:INSURANCE_ID]")
