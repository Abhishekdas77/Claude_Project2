import io
import json

import docx

from src.pipelines.ingest.loaders import load_all, load_bytes, load_document
from src.storage.blob import LocalBlobStore
from tests.ingest.conftest import minimal_pdf


def _docx_bytes() -> bytes:
    d = docx.Document()
    d.add_heading("Warfarin Dosing SOP", level=1)
    d.add_paragraph("Initial dosing per protocol.")
    d.add_heading("Dosage Table", level=2)
    t = d.add_table(rows=2, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Drug", "Dose"
    t.rows[1].cells[0].text, t.rows[1].cells[1].text = "warfarin", "5 mg"
    d.add_paragraph("WARNING: Contraindicated in pregnancy.")
    buf = io.BytesIO(); d.save(buf)
    return buf.getvalue()


FHIR = {
    "resourceType": "Bundle",
    "entry": [{"resource": {
        "resourceType": "MedicationRequest", "id": "mr1",
        "medicationCodeableConcept": {"coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "11289", "display": "Coumadin"}]},
        "reasonCode": [{"coding": [{"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "I48.91"}]}],
    }}],
}


def test_docx_headers_and_table():
    doc = load_bytes(_docx_bytes(), "sop/warfarin_sop.docx", "hospA")
    assert doc.doc_id == "warfarin_sop" and doc.tenant_id == "hospA" and doc.source_type == "docx"
    assert [s.header for s in doc.sections] == ["Warfarin Dosing SOP", "Dosage Table"]
    assert "| warfarin | 5 mg |" in doc.sections[1].text and "Contraindicated" in doc.sections[1].text


def test_pdf_sections():
    pdf = minimal_pdf(["CLINICAL PROTOCOL", "Warfarin is monitored by INR.", "CONTRAINDICATIONS", "Avoid in pregnancy."])
    doc = load_bytes(pdf, "protocol.pdf", "hospA")
    assert doc.source_type == "pdf"
    assert [s.header for s in doc.sections] == ["CLINICAL PROTOCOL", "CONTRAINDICATIONS"]
    assert "INR" in doc.sections[0].text


def test_fhir_bundle_keeps_resource():
    doc = load_bytes(json.dumps(FHIR).encode(), "bundle.json", "hospA")
    assert doc.source_type == "fhir" and doc.sections[0].header == "MedicationRequest/mr1"
    assert doc.sections[0].metadata["fhir_resource"]["id"] == "mr1"
    assert "Coumadin" in doc.sections[0].text


def test_markdown_and_blob_store(tmp_path):
    store = LocalBlobStore(tmp_path)
    store.put("raw", "a/note.md", b"# Intro\nHello.\n\n## Dosing\nTake daily.")
    store.put("raw", "a/ignore.bin", b"x")
    doc = load_document(store, "raw", "a/note.md", "t1")
    assert [(s.header, s.level) for s in doc.sections] == [("Intro", 1), ("Dosing", 2)]
    assert [d.doc_id for d in load_all(store, "raw", "t1")] == ["note"]
