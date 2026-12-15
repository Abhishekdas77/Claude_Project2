# Indexing & retrieval notes

**Run:** `make data && make ingest` (BACKEND=local writes Blob to `data/local/blob`, Cosmos stand-in to `data/local/cosmos`),
then `python -m scripts.eval_retrieval`. `EMBEDDING_MODE=hash` swaps bge for a fast lexical stand-in (tests only).

**Granularities** (bge-base-en-v1.5, 768-d, L2-normalised, batch 32; queries get the BGE instruction prefix)
- entity: name + type + aliases + codes + description of each canonical node
- community: Louvain (seed 42, up to 2 levels) summaries (mock extractive summariser offline, LLM when `LLM_MODE=live`)
- chunk: the 500-token parent chunk that triples cite via `provenance`

**Retrieval:** dense entity search + exact entity linking + PageRank (within the candidate pool) → RRF (`rrf_k`) → top 5 seeds →
k-hop BFS (`max_hops`, 1–3, undirected over typed edges) → edge score `weight × 0.7^(hop-1) × (0.5 + best endpoint cosine)` →
top `top_k_edges` → parent chunks = RRF(edge-evidence ranking, dense chunk ranking).

**Tenant isolation:** one HNSW index per (granularity, tenant); graph partitions per tenant; every Cosmos call needs a tenant id and
is a single-partition query; the retriever re-checks chunks/edges before returning (`TenantIsolationError`).

**Cosmos vectors:** the `embeddings` container is created with a vector embedding policy (cosine, 768-d, float32) and a `diskANN`
vector index; search uses `VectorDistance` inside the tenant partition. If the SDK or account doesn't support it (older
`azure-cosmos`, vector feature not enabled) the store logs a warning, creates a plain container, and `vector_search` falls back to
client-side cosine over the tenant partition. The in-process HNSW index is the primary query path either way; Cosmos holds the
durable copy used to rebuild it. **The Azure paths are written but have not been run against a real account.**
Note: Cosmos DiskANN needs a few thousand vectors to be worthwhile; this corpus is ~100 per tenant.
