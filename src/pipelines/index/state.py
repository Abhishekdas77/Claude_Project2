"""In-memory index state shared by the builder, persistence layer and retriever."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.pipelines.index.community import Community
from src.pipelines.index.graph_store import GraphStore
from src.pipelines.index.vector_index import VectorStore
from src.pipelines.ingest.models import Chunk


@dataclass
class IndexState:
    graph: GraphStore = field(default_factory=GraphStore)
    vectors: VectorStore = field(default_factory=VectorStore)
    chunks: dict[str, dict[str, Chunk]] = field(default_factory=dict)  # tenant -> chunk_id -> Chunk
    communities: dict[str, dict[str, Community]] = field(default_factory=dict)  # tenant -> id -> Community
    embedding_model: str = ""
    embedding_dim: int = 0

    def tenants(self) -> list[str]:
        return sorted(set(self.chunks) | set(self.graph.tenants()))
