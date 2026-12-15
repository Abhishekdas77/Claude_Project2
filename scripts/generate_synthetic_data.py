"""Generate the SYNTHETIC multi-tenant corpus + golden eval set.

    python -m scripts.generate_synthetic_data [--out data/raw] [--eval data/eval/golden_set.json] [--no-upload]

Writes PDFs / DOCX SOPs / FHIR JSON to data/raw/<tenant>/<type>/ and uploads the same
relative paths to the `raw-docs` blob container (local folder in BACKEND=local, Azure
Blob in BACKEND=azure). Output is deterministic. NO real patient data: every name, MRN,
SSN (000-prefix = invalid), phone (555-01xx) and email (example.test) is fictional.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `python scripts/generate_synthetic_data.py`
    sys.path.insert(0, str(ROOT))

import docx  # noqa: E402
from reportlab import rl_config  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer  # noqa: E402

from scripts.synthetic_content import (  # noqa: E402
    DOCS, FHIR_PLAN, GOLDEN_SPEC, ICD10, PATIENTS, RXNORM, TENANTS, DocSpec, Table,
)
from src.config import get_settings  # noqa: E402
from src.pipelines.ingest.chunker import EntityAwareChunker  # noqa: E402
from src.pipelines.ingest.entity_resolver import get_default_resolver  # noqa: E402
from src.pipelines.ingest.loaders import load_bytes  # noqa: E402
from src.storage.blob import BlobStore, get_blob_store  # noqa: E402

rl_config.invariant = 1  # reproducible PDFs (fixed dates/ids)
FIXED_TS = dt.datetime(2026, 1, 1, 0, 0, 0)
SUBDIR = {"pdf": "pdf", "docx": "docx", "json": "fhir"}


# --------------------------------------------------------------------------- renderers
def _table_lines(t: Table) -> list[str]:
    rows = [t.header, ["---"] * len(t.header), *t.rows]
    return ["| " + " | ".join(r) + " |" for r in rows]


def render_pdf(spec: DocSpec) -> bytes:
    ss = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=ss["Title"], fontSize=14, leading=18, alignment=0)
    head = ParagraphStyle("h", parent=ss["Heading2"], fontSize=11, leading=14, spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=13)
    warn = ParagraphStyle("w", parent=body, fontName="Helvetica-Bold")
    mono = ParagraphStyle("m", fontName="Courier", fontSize=7, leading=9)
    story = [Paragraph(escape(spec.title), title), Spacer(1, 6)]
    for header, blocks in spec.sections:
        story.append(Paragraph(escape(header), head))
        for b in blocks:
            if isinstance(b, Table):
                story += [Preformatted("\n".join(_table_lines(b)), mono), Spacer(1, 6)]
            elif b.startswith("WARNING"):
                story.append(Paragraph(escape(b), warn))
            else:
                story.append(Paragraph(escape(b), body))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=letter, title=spec.title, author="synthetic", leftMargin=50,
                      rightMargin=50, topMargin=50, bottomMargin=50).build(story)
    return buf.getvalue()


def render_docx(spec: DocSpec) -> bytes:
    d = docx.Document()
    d.core_properties.created = d.core_properties.modified = FIXED_TS
    d.core_properties.author = "synthetic"
    d.add_paragraph(spec.title, style="Title")
    for header, blocks in spec.sections:
        d.add_heading(header, level=1)
        for b in blocks:
            if isinstance(b, Table):
                t = d.add_table(rows=1 + len(b.rows), cols=len(b.header))
                t.style = "Table Grid"
                for j, h in enumerate(b.header):
                    t.rows[0].cells[j].text = h
                for i, r in enumerate(b.rows, 1):
                    for j, c in enumerate(r):
                        t.rows[i].cells[j].text = c
            else:
                d.add_paragraph(b)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# --------------------------------------------------------------------------- FHIR
def _cc(system: str, code: str, display: str) -> dict:
    return {"coding": [{"system": system, "code": code, "display": display}], "text": display}


def _meta(tenant: str) -> dict:
    return {"tag": [{"system": "urn:hospital_tenant_id", "code": tenant}, {"system": "urn:synthetic", "code": "SYNTHETIC"}]}


def fhir_resources(tenant: str) -> dict[str, dict]:
    """filename -> resource. Seeds fake PHI (name/MRN/SSN/phone/email/DOB) for redaction tests."""
    p, plan = PATIENTS[tenant], FHIR_PLAN[tenant]
    t = tenant.lower()
    full = f"{' '.join(p['given'])} {p['family']}"
    ref = {"reference": f"Patient/{p['id']}", "display": full}
    out: dict[str, dict] = {}

    out[f"{t}_patient_001.json"] = {
        "resourceType": "Patient", "id": p["id"], "meta": _meta(tenant),
        "identifier": [{"type": {"text": "MRN"}, "value": p["mrn"]}, {"type": {"text": "SSN"}, "value": p["ssn"]}],
        "name": [{"family": p["family"], "given": p["given"]}],
        "telecom": [{"system": "phone", "value": p["phone"]}, {"system": "email", "value": p["email"]}],
        "birthDate": p["dob"],
        "address": [{"line": ["100 Synthetic Way"], "city": "Faketown", "state": "ZZ", "postalCode": "00000"}],
    }
    for cid, code, display in plan["conditions"]:
        out[f"{t}_condition_{cid}_001.json"] = {
            "resourceType": "Condition", "id": f"cond-{t}-{cid}", "meta": _meta(tenant),
            "clinicalStatus": {"text": "active"}, "code": _cc(ICD10, code, display), "subject": ref,
        }
    for mid, rx, brand, reason, dose in plan["meds"]:
        res = {
            "resourceType": "MedicationRequest", "id": f"mr-{t}-{mid}", "meta": _meta(tenant),
            "status": "active", "intent": "order", "medicationCodeableConcept": _cc(RXNORM, rx, brand),
            "subject": ref, "dosageInstruction": [{"text": dose}],
            "note": [{"text": f"Pharmacist call-back note: patient {full} (MRN {p['mrn']}, SSN {p['ssn']}) "
                              f"can be reached at {p['phone']} or {p['email']}; DOB {p['dob']}."}],
        }
        res["reasonCode"] = [_cc(ICD10, *reason)] if reason else [{"text": "oropharyngeal candidiasis"}]
        out[f"{t}_medicationrequest_{mid}_001.json"] = res
    out[f"{t}_coverage_001.json"] = {
        "resourceType": "Coverage", "id": f"cov-{t}-001", "meta": _meta(tenant), "status": "active",
        "type": {"text": "Prescription drug plan"}, "subscriberId": p["sub"], "beneficiary": ref,
        "payor": [{"display": plan["payor"]}], "class": [{"type": {"text": "plan"}, "name": "Rx", "value": plan["plan"]}],
    }
    for i, (kind, a, b, effect) in enumerate(plan["cuds"], 1):
        if kind == "interaction":
            res = {"resourceType": "ClinicalUseDefinition", "id": f"cud-{t}-{i}", "meta": _meta(tenant),
                   "type": "interaction", "subject": [{"concept": _cc(RXNORM, *a)}],
                   "interaction": {"interactant": [{"item": {"concept": _cc(RXNORM, *b)}}],
                                   "effect": {"concept": {"text": effect}}}}
        else:
            res = {"resourceType": "ClinicalUseDefinition", "id": f"cud-{t}-{i}", "meta": _meta(tenant),
                   "type": "contraindication", "subject": [{"concept": _cc(RXNORM, *a)}],
                   "contraindication": {"diseaseSymptomProcedure": {"concept": _cc(ICD10, *b)}}}
        out[f"{t}_clinicaluse_{kind}_{i:03d}.json"] = res
    return out


# --------------------------------------------------------------------------- corpus + golden
def build_corpus() -> dict[str, tuple[str, bytes]]:
    """relative blob name (<tenant>/<type>/<file>) -> (kind, bytes)"""
    corpus: dict[str, tuple[str, bytes]] = {}
    for spec in DOCS:
        data = render_pdf(spec) if spec.kind == "pdf" else render_docx(spec)
        corpus[f"{spec.tenant}/{SUBDIR[spec.kind]}/{spec.filename}"] = (spec.kind, data)
    for tenant in TENANTS:
        for fname, res in fhir_resources(tenant).items():
            corpus[f"{tenant}/fhir/{fname}"] = ("json", (json.dumps(res, indent=2, sort_keys=True) + "\n").encode())
    return corpus


def _norm(s: str) -> str:
    return " ".join(s.split())


def verify_pdf_sections(corpus: dict[str, tuple[str, bytes]]) -> None:
    """Loader must recover exactly the authored section headers from every PDF/DOCX."""
    for spec in DOCS:
        name = f"{spec.tenant}/{SUBDIR[spec.kind]}/{spec.filename}"
        doc = load_bytes(corpus[name][1], spec.filename, spec.tenant)
        got = [s.header for s in doc.sections]
        want = (["Document"] if got and got[0] == "Document" else []) + [h for h, _ in spec.sections]
        if got != want:
            raise AssertionError(f"{spec.filename}: sections {got} != expected {want}")


def build_golden(corpus: dict[str, tuple[str, bytes]]) -> dict:
    chunker = EntityAwareChunker()  # settings defaults (500/50), env-overridable
    resolver = get_default_resolver()
    docs_by_key = {}
    for spec in DOCS:
        name = f"{spec.tenant}/{SUBDIR[spec.kind]}/{spec.filename}"
        doc = load_bytes(corpus[name][1], spec.filename, spec.tenant)
        docs_by_key[spec.key] = (spec, chunker.chunk_document(doc).chunks)

    items = []
    counters: dict[int, int] = {}
    for g in GOLDEN_SPEC:
        hops = g["hop_count"]
        counters[hops] = counters.get(hops, 0) + 1
        chunk_ids: list[str] = []
        docs: list[str] = []
        for key, needle in g["support"]:
            spec, chunks = docs_by_key[key]
            if spec.tenant != g["tenant_id"]:
                raise AssertionError(f"gold item crosses tenants: {g['question']!r} uses {key}")
            hit = next((c for c in chunks if _norm(needle) in _norm(c.text)), None)
            if hit is None:
                raise AssertionError(f"needle not found in {key}: {needle!r}")
            if hit.chunk_id not in chunk_ids:
                chunk_ids.append(hit.chunk_id)
            if key not in docs:
                docs.append(key)
        for n in g["gold_node_ids"]:
            if resolver.get(n) is None:
                raise AssertionError(f"unknown node id {n}")
        label = {1: "sop_lookup", 2: "two_hop", 3: "three_hop"}[hops]
        items.append({
            "id": f"{label}_{counters[hops]:02d}", "tenant_id": g["tenant_id"], "hop_count": hops,
            "question": g["question"], "gold_answer": g["gold_answer"],
            "gold_node_ids": g["gold_node_ids"], "gold_chunk_ids": chunk_ids, "gold_doc_ids": docs,
        })
    return {
        "_note": "SYNTHETIC golden set. gold_chunk_ids are valid for the chunking below; regenerate "
                 "with `make data` if chunk_size/chunk_overlap change.",
        "chunking": {"chunk_size": chunker.chunk_size, "chunk_overlap": chunker.chunk_overlap, "encoding": "cl100k_base"},
        "counts": {"single_hop": counters[1], "two_hop": counters[2], "three_hop": counters[3], "total": len(items)},
        "items": items,
    }


# --------------------------------------------------------------------------- main
def generate(out_dir: Path, eval_path: Path, store: BlobStore | None, container: str) -> dict:
    corpus = build_corpus()
    verify_pdf_sections(corpus)
    for name, (_, data) in corpus.items():
        p = out_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        if store is not None:
            store.put(container, name, data)
    golden = build_golden(corpus)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(golden, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"files": len(corpus), "golden": golden["counts"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--eval", default=str(ROOT / "data" / "eval" / "golden_set.json"))
    ap.add_argument("--no-upload", action="store_true", help="only write local files")
    a = ap.parse_args()
    s = get_settings()
    store = None if a.no_upload else get_blob_store(s)
    info = generate(Path(a.out), Path(a.eval), store, s.azure_blob_container_raw)
    where = "skipped" if store is None else f"{s.backend} backend, container '{s.azure_blob_container_raw}'"
    print(json.dumps({**info, "out": a.out, "upload": where}, indent=2))


if __name__ == "__main__":
    main()
