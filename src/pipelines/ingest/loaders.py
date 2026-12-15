"""Loaders: PDF, DOCX, FHIR/JSON (and .txt/.md) -> normalized Document objects.

Reads bytes from a BlobStore (local or Azure) so the same code runs in both modes.
Tables are rendered as pipe tables ("| a | b |") so the chunker can keep them atomic.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import PurePosixPath
from typing import Any

from src.pipelines.ingest.models import Document, Section
from src.storage.blob import BlobStore

NUMBERED_HDR_RE = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?|[IVX]+\.)\s+[A-Z][A-Za-z/&,'() -]{2,80}$")
MD_HDR_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
EXT_TYPE = {".pdf": "pdf", ".docx": "docx", ".json": "json", ".txt": "text", ".md": "text"}


def make_doc_id(name: str) -> str:
    stem = PurePosixPath(name).stem
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").lower() or "doc"


# ---------- header detection for flat text ----------
def _looks_like_header(line: str, next_blank: bool) -> bool:
    s = line.strip()
    if not s or len(s) > 90 or s.endswith((".", ",", ";")) and not NUMBERED_HDR_RE.match(s):
        return False
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    if s.isupper() and len(letters) >= 3:
        return True
    if NUMBERED_HDR_RE.match(s) and not s.endswith("."):
        return True
    return s.endswith(":") and next_blank and len(s.split()) <= 8


def sections_from_text(text: str, default_header: str) -> list[Section]:
    """Split flat text into sections using markdown / ALL-CAPS / numbered headers."""
    lines = text.replace("\r\n", "\n").split("\n")
    sections: list[Section] = []
    header, level, buf = default_header, 1, []

    def close() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(header=header, text=body, level=level))

    for i, line in enumerate(lines):
        md = MD_HDR_RE.match(line)
        nxt_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
        if md:
            close(); buf.clear()
            header, level = md.group(2), len(md.group(1))
        elif _looks_like_header(line, nxt_blank):
            close(); buf.clear()
            header, level = line.strip().rstrip(":"), 1
        else:
            buf.append(line)
    close()
    return sections or [Section(header=default_header, text=text.strip())]


# ---------- per-format loaders ----------
LABEL_START_RE = re.compile(r"^(?:WARNINGS?|CONTRAINDICATIONS?|CAUTION|PRECAUTIONS?)\b\s*[:\-]", re.I)


def reflow_pdf_text(text: str) -> str:
    """pypdf returns hard-wrapped lines with no paragraph breaks. Rebuild blocks: join wrapped
    lines into paragraphs, isolate headers, and put blank lines around pipe-tables and
    WARNING/CONTRAINDICATION paragraphs so the chunker can see (and keep atomic) those units."""
    out: list[str] = []
    para: list[str] = []
    prev_pipe = False

    def flush() -> None:
        if para:
            out.append(" ".join(para))
            para.clear()

    for raw in text.replace("\r\n", "\n").split("\n"):
        s = raw.strip()
        if not s:
            flush(); out.append(""); prev_pipe = False
            continue
        if s.startswith("|"):
            if not prev_pipe:
                flush(); out.append("")
            out.append(s); prev_pipe = True
            continue
        if prev_pipe:
            out.append(""); prev_pipe = False
        if _looks_like_header(s, False):
            flush(); out += ["", s, ""]
        else:
            if LABEL_START_RE.match(s):
                flush(); out.append("")
            para.append(s)
    flush()
    return "\n".join(out)


def _load_pdf(data: bytes, doc_id: str) -> tuple[list[Section], dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    text = "\n".join((p.extract_text() or "") for p in reader.pages)
    return sections_from_text(reflow_pdf_text(text), "Document"), {"pages": len(reader.pages)}


def _table_to_text(rows: list[list[str]]) -> str:
    rows = [[c.replace("\n", " ").strip() for c in r] for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    out = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join("---" for _ in rows[0]) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _load_docx(data: bytes, doc_id: str) -> tuple[list[Section], dict[str, Any]]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(io.BytesIO(data))
    sections: list[Section] = []
    header, level, buf = "Document", 1, []

    def close() -> None:
        body = "\n\n".join(b for b in buf if b).strip()
        if body:
            sections.append(Section(header=header, text=body, level=level))

    for child in d.element.body.iterchildren():  # preserve paragraph/table order
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, d)
            style = (p.style.name if p.style is not None else "") or ""
            m = re.match(r"Heading (\d)", style)
            if m and p.text.strip():
                close(); buf.clear()
                header, level = p.text.strip(), int(m.group(1))
            elif p.text.strip():
                buf.append(p.text.strip())
        elif tag == "tbl":
            buf.append(_table_to_text([[c.text for c in r.cells] for r in Table(child, d).rows]))
    close()
    return sections or [Section(header="Document", text="")], {}


def _fhir_resources(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, dict) and obj.get("resourceType") == "Bundle":
        return [e["resource"] for e in obj.get("entry", []) if isinstance(e.get("resource"), dict)]
    if isinstance(obj, dict) and "resourceType" in obj:
        return [obj]
    if isinstance(obj, list) and all(isinstance(x, dict) and "resourceType" in x for x in obj):
        return list(obj)
    return []


def _coding_text(cc: dict[str, Any] | None) -> str:
    if not cc:
        return ""
    displays = {c.get("display") for c in cc.get("coding", [])}
    bits = [cc.get("text", "") if cc.get("text") not in displays else ""]
    for c in cc.get("coding", []):
        bits.append(f"{c.get('display', '')} ({c.get('system', '').rsplit('/', 1)[-1]}:{c.get('code', '')})")
    return " ".join(b for b in bits if b).strip()


def _label(x: Any) -> str:
    """Best-effort text for a CodeableConcept / CodeableReference / Reference."""
    if not isinstance(x, dict):
        return str(x) if x else ""
    for k in ("concept", "itemCodeableConcept", "item", "diseaseSymptomProcedure"):
        if isinstance(x.get(k), dict):
            return _label(x[k])
    if "coding" in x or "text" in x:
        return _coding_text(x)
    return x.get("display", "") or x.get("reference", "")


def _as_list(v: Any) -> list[Any]:
    return v if isinstance(v, list) else ([v] if v else [])


def render_fhir_resource(res: dict[str, Any]) -> str:
    """Readable rendering of a FHIR resource. Identifiers/names/phones are deliberately
    included (synthetic) so downstream PHI redaction has something to catch."""
    rt = res.get("resourceType", "Resource")
    L = [f"{rt} {res.get('id', '')}".strip()]
    if rt == "Patient":
        for n in res.get("name", []):
            L.append("name: " + " ".join([*n.get("given", []), n.get("family", "")]).strip())
        for i in res.get("identifier", []):
            L.append(f"identifier {(i.get('type') or {}).get('text', '')}: {i.get('value', '')}")
        for t in res.get("telecom", []):
            L.append(f"{t.get('system', 'contact')}: {t.get('value', '')}")
        if res.get("birthDate"):
            L.append(f"birthDate: {res['birthDate']}")
        for a in res.get("address", []):
            L.append("address: " + ", ".join([*a.get("line", []), a.get("city", ""), a.get("state", ""), a.get("postalCode", "")]))
    elif rt == "Coverage":
        L.append("payor: " + "; ".join(_label(p) for p in res.get("payor", [])))
        L.append(f"subscriberId: {res.get('subscriberId', '')}")
        for c in res.get("class", []):
            L.append(f"plan class {(c.get('type') or {}).get('text', '')}: {c.get('name', '')} {c.get('value', '')}".strip())
    elif rt == "ClinicalUseDefinition":
        subj = " and ".join(filter(None, (_label(s) for s in res.get("subject", []))))
        if res.get("type") == "interaction":
            inter = (res.get("interaction") or {})
            others = " and ".join(filter(None, (_label(i) for i in inter.get("interactant", []))))
            L.append(f"{subj} interacts with {others}.")
            if inter.get("effect"):
                L.append(f"effect: {_label(inter['effect'])}")
        elif res.get("type") == "contraindication":
            dz = _label((res.get("contraindication") or {}).get("diseaseSymptomProcedure"))
            L.append(f"{subj} is contraindicated in {dz}.")
    for key in ("code", "medicationCodeableConcept", "type", "category"):
        if isinstance(res.get(key), dict):
            L.append(f"{key}: {_coding_text(res[key])}")
    if "reasonCode" in res:
        L.append("reason: " + "; ".join(_label(r) for r in _as_list(res["reasonCode"])))
    for d in res.get("dosageInstruction", []):
        L.append(f"dosage: {d.get('text', '')}")
    if isinstance(res.get("subject"), dict) and rt != "ClinicalUseDefinition":
        L.append(f"subject: {_label(res['subject'])}")
    for n in _as_list(res.get("note")):
        L.append(n.get("text", "") if isinstance(n, dict) else str(n))
    return "\n".join(l for l in L if l and l.strip())


def _load_json(data: bytes, doc_id: str) -> tuple[list[Section], dict[str, Any], str]:
    obj = json.loads(data.decode("utf-8"))
    resources = _fhir_resources(obj)
    if resources:
        sections = [
            Section(
                header=f"{r.get('resourceType')}/{r.get('id', i)}",
                text=render_fhir_resource(r),
                level=2,
                metadata={"fhir_resource": r},
            )
            for i, r in enumerate(resources)
        ]
        return sections, {"resource_count": len(resources)}, "fhir"
    # generic JSON: one section per top-level key
    if isinstance(obj, dict):
        sections = [
            Section(header=str(k), text=v if isinstance(v, str) else json.dumps(v, indent=1, sort_keys=True))
            for k, v in obj.items()
        ]
    else:
        sections = [Section(header="data", text=json.dumps(obj, indent=1, sort_keys=True))]
    return sections, {}, "json"


def load_bytes(data: bytes, name: str, tenant_id: str, source_uri: str = "") -> Document:
    ext = PurePosixPath(name).suffix.lower()
    if ext not in EXT_TYPE:
        raise ValueError(f"unsupported file type {ext!r} for {name}")
    doc_id = make_doc_id(name)
    meta: dict[str, Any] = {}
    stype = EXT_TYPE[ext]
    if stype == "pdf":
        sections, meta = _load_pdf(data, doc_id)
    elif stype == "docx":
        sections, meta = _load_docx(data, doc_id)
    elif stype == "json":
        sections, meta, stype = _load_json(data, doc_id)
    else:
        sections = sections_from_text(data.decode("utf-8"), "Document")
    sections = [s for s in sections if s.text.strip()]
    return Document(
        doc_id=doc_id, tenant_id=tenant_id, source_type=stype,  # type: ignore[arg-type]
        title=PurePosixPath(name).stem, source_uri=source_uri or name,
        sections=sections, metadata=meta,
    )


def load_document(store: BlobStore, container: str, name: str, tenant_id: str) -> Document:
    return load_bytes(store.get(container, name), name, tenant_id, f"{container}/{name}")


def load_all(store: BlobStore, container: str, tenant_id: str, prefix: str = "") -> list[Document]:
    return [
        load_document(store, container, n, tenant_id)
        for n in store.list(container, prefix)
        if PurePosixPath(n).suffix.lower() in EXT_TYPE
    ]
