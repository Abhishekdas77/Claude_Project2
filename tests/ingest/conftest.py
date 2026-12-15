import pytest

from src.pipelines.ingest.entity_resolver import EntityResolver
from src.pipelines.ingest.models import Document, Section


@pytest.fixture(scope="session")
def resolver() -> EntityResolver:
    return EntityResolver.from_dir()


def make_doc(sections: list[Section], doc_id: str = "sop1", tenant: str = "hospA") -> Document:
    return Document(doc_id=doc_id, tenant_id=tenant, source_type="text", title=doc_id, sections=sections)


def long_text(n: int, subject: str = "warfarin") -> str:
    return " ".join(
        f"Note {i}: {subject} dosing requires INR monitoring in patients with atrial fibrillation and clinic review {i}."
        for i in range(n)
    )


def minimal_pdf(lines: list[str]) -> bytes:
    """Hand-rolled single-page PDF (Helvetica text) so tests need no PDF writer dependency."""
    esc = lambda t: t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = "BT /F1 12 Tf 14 TL 50 750 Td " + " ".join(f"({esc(l)}) Tj T*" for l in lines) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offs).encode()
    out += f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out
