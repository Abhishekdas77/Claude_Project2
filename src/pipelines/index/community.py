"""Hierarchical community detection (Louvain) + summarisation (mock or LLM)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

import networkx as nx

from src.config import Settings, get_settings
from src.pipelines.index.graph_store import GraphStore

log = logging.getLogger(__name__)
MIN_COMMUNITY_SIZE = 2


@dataclass
class Community:
    community_id: str
    tenant_id: str
    level: int  # 0 = finest
    node_ids: list[str]
    summary: str = ""
    edge_ids: list[str] = field(default_factory=list)
    parent_id: str | None = None


def detect_communities(graph: GraphStore, tenant_id: str, max_levels: int = 2, seed: int = 42) -> list[Community]:
    """Louvain on the tenant's weighted graph; level 0 = finest partition, later levels coarser.
    Isolated nodes and singleton communities are skipped. Deterministic for a fixed seed."""
    g = graph.to_networkx(tenant_id)
    g = g.subgraph([n for n in g if g.degree(n) > 0]).copy()
    if g.number_of_edges() == 0:
        return []
    partitions = list(nx.community.louvain_partitions(g, weight="weight", seed=seed))[:max_levels]
    out: list[Community] = []
    seen: list[frozenset[str]] = []
    prev_level: list[Community] = []
    for level, part in enumerate(partitions):
        groups = sorted((sorted(c) for c in part if len(c) >= MIN_COMMUNITY_SIZE), key=lambda c: c[0])
        groups = [c for c in groups if frozenset(c) not in seen]  # identical to a finer level -> drop
        cur: list[Community] = []
        for i, nodes in enumerate(groups):
            seen.append(frozenset(nodes))
            members = set(nodes)
            eids = sorted(e.edge_id for e in graph.edges(tenant_id) if e.head in members and e.tail in members)
            c = Community(f"COMM:{tenant_id}:L{level}:{i}", tenant_id, level, nodes, edge_ids=eids)
            for child in prev_level:  # link finer communities to the coarser one containing them
                if set(child.node_ids) <= members:
                    child.parent_id = c.community_id
            cur.append(c)
        out += cur
        prev_level = cur or prev_level
    return out


class Summarizer(Protocol):
    name: str

    def summarize(self, facts: list[str], node_names: list[str]) -> str: ...


class MockSummarizer:
    """Deterministic extractive summary: entity roster + strongest relations."""

    name = "mock"

    def summarize(self, facts: list[str], node_names: list[str]) -> str:
        head = f"Community of {len(node_names)} entities: " + ", ".join(node_names[:12])
        head += ", ..." if len(node_names) > 12 else ""
        return head + ". Key relations: " + "; ".join(facts[:8]) + "." if facts else head + "."


class LLMSummarizer:
    """Live summariser via LangChain (not exercised offline)."""

    def __init__(self, settings: Settings) -> None:
        azure = bool(settings.azure_openai_endpoint and settings.azure_openai_api_key)
        if not azure and settings.openai_api_key is None:
            raise RuntimeError("LLM_MODE=live requires OPENAI_API_KEY or Azure OpenAI settings")
        if azure:
            from langchain_openai import AzureChatOpenAI

            self._m = AzureChatOpenAI(azure_endpoint=settings.azure_openai_endpoint, api_key=settings.azure_openai_api_key,
                                      api_version=settings.azure_openai_api_version, azure_deployment=settings.llm_model,
                                      temperature=settings.synthesis_temperature)
        else:
            from langchain_openai import ChatOpenAI

            self._m = ChatOpenAI(model=settings.llm_model, api_key=settings.openai_api_key,
                                 base_url=settings.openai_base_url, temperature=settings.synthesis_temperature)
        self.name = f"live:{settings.llm_model}"

    def summarize(self, facts: list[str], node_names: list[str]) -> str:
        prompt = ("Summarize this cluster of clinical knowledge-graph facts in 2-3 sentences. "
                  "Use only the facts given.\nEntities: " + ", ".join(node_names) + "\nFacts:\n" + "\n".join(facts))
        return str(self._m.invoke(prompt).content).strip()


def get_summarizer(settings: Settings | None = None) -> Summarizer:
    s = settings or get_settings()
    return LLMSummarizer(s) if s.llm_mode == "live" else MockSummarizer()


def summarize_communities(graph: GraphStore, communities: list[Community], summarizer: Summarizer) -> list[Community]:
    for c in communities:
        names = {n.node_id: n.name for n in graph.nodes(c.tenant_id) if n.node_id in set(c.node_ids)}
        edges = sorted((graph.get_edge(c.tenant_id, i) for i in c.edge_ids), key=lambda e: (-e.weight, e.edge_id))  # type: ignore[union-attr]
        facts = [f"{names.get(e.head, e.head)} {e.relation} {names.get(e.tail, e.tail)}" for e in edges]  # type: ignore[union-attr]
        try:
            c.summary = summarizer.summarize(facts, [names[n] for n in c.node_ids if n in names])
        except Exception as exc:
            log.warning("community summary failed (%s); using mock", exc)
            c.summary = MockSummarizer().summarize(facts, [names[n] for n in c.node_ids if n in names])
    return communities
