"""Shared data models for the ingestion pipeline."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Section(BaseModel):
    header: str
    text: str
    level: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    doc_id: str
    tenant_id: str
    source_type: Literal["pdf", "docx", "fhir", "json", "text"]
    title: str
    source_uri: str = ""
    sections: list[Section] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    tenant_id: str
    section_header: str
    section_index: int  # position of the section in the doc
    index_in_section: int
    text: str  # includes the header line (and overlap prefix, if any)
    token_count: int
    overlap_tokens: int = 0
    atomic: bool = False  # contains a table(+warning) kept whole
    entity_ids: list[str] = Field(default_factory=list)  # chunk -> entities
    metadata: dict[str, Any] = Field(default_factory=dict)


class EdgeType(str, Enum):
    INTERACTS_WITH = "INTERACTS_WITH"
    INHIBITS_ENZYME = "INHIBITS_ENZYME"
    INDUCES_ENZYME = "INDUCES_ENZYME"
    METABOLIZED_BY = "METABOLIZED_BY"
    REQUIRES_DOSE_ADJUSTMENT = "REQUIRES_DOSE_ADJUSTMENT"
    REQUIRES_PRIOR_AUTH = "REQUIRES_PRIOR_AUTH"
    CONTRAINDICATED_IN = "CONTRAINDICATED_IN"
    TREATS = "TREATS"
    GOVERNED_BY = "GOVERNED_BY"
    HAS_ADVERSE_EFFECT = "HAS_ADVERSE_EFFECT"


class Triple(BaseModel):
    head: str  # canonical node_id (or UNRESOLVED:<slug>)
    relation: EdgeType
    tail: str
    provenance: str  # chunk_id
    weight: float = Field(0.5, ge=0.0, le=1.0)
    method: Literal["llm", "mock", "rule", "fhir"] = "rule"
    resolved: bool = True  # both endpoints mapped to canonical nodes
    evidence: str = ""

    def key(self) -> tuple[str, str, str, str]:
        return (self.head, self.relation.value, self.tail, self.provenance)

    def to_record(self) -> dict[str, Any]:
        return {
            "head": self.head,
            "relation": self.relation.value,
            "tail": self.tail,
            "provenance": self.provenance,
            "weight": self.weight,
            "method": self.method,
            "resolved": self.resolved,
        }
