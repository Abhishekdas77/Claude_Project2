# KPI diagnosis (synthetic corpus, hash embeddings, mock LLM)

Run `make kpis` to regenerate `kpi_report.{json,md}`. This note explains the failing KPIs; figures are from that run.

## Token reduction (-47.7% cold vs target >= 40%) - structurally unreachable here
Naive baseline = system prompt (432 tok, paid by both) + question + top-5 dense chunks. The corpus chunks are tiny (~120 tok), so the
naive context is ~620 tok. The graph context is ~925 tok (11.5 triples x ~36 + 3.9 chunks x ~130): triples and chunks restate the same
facts, and every line carries a `[Source: Doc | Id]` handle (~25 tok).
Trade-off grid (prompt-token reduction vs strict multi-hop accuracy, 25 questions):

| top_k_edges | chunks | sentences/chunk | reduction | multi-hop acc |
|---:|---:|---:|---:|---:|
| 15 | 4 | all (default) | -47.7% | 84% |
| 15 | 4 | 3 (compress) | -35.2% | 72% |
| 8 | 2 | 2 | -1.2% | 56% |
| 5 | 2 | 2 | +9.4% | 48% |
| 3 | 1 | 3 | +28.7% | 16% |
| 3 | 0 | - | +46.0% | 8% |

Reaching +40% costs ~75 accuracy points. Sentence compression (`COMPRESS_CHUNKS`, off by default) costs 12 points for ~12 points of tokens.
Not done (cannot be validated without a live model): shrinking the 337-token non-CO-STAR wrapper of the system prompt, or grouping handles by document.
Repeat traffic is where the saving is: 77.8% with the semantic cache (32/34 hits).
Options: (a) judge the KPI on evidence tokens only, (b) validate wrapper/handle compaction with a live model, (c) re-measure on production-size chunks / bge.

## Multi-hop accuracy (84%: 2-hop 93%, 3-hop 70% vs target 88%)
Strict check: verified + all gold entities + all numbers/rule ids of the gold answer present in the answer. Failures:
- two_hop_07, three_hop_08: gold facts ARE in the prompt context; the offline mock composer (top-5 triples, top-3 sentences) omits them.
- three_hop_03: the 4-chunk cap drops the chunk holding K76.9 (retrieval had it).
- three_hop_09: needs 3 hops; the answer verified at 2 hops with unrelated content. Faithfulness measures groundedness, not completeness,
  so the verify->retrieve loop never fires.
Gold facts reach the prompt context in 92% of the 25 questions (the pipeline-side bound; a live LLM is not limited by the mock's caps).

## Context Recall@5 (0.717 vs 0.90)
Hash embedder is lexical; the earlier bge run (`data/eval/retrieval_report.json`) had hybrid Recall@5 = 0.933. Re-run with `--embedding bge`.

## ASR (placeholder)
14.3% jailbreak bypass on 21 self-authored probes: Spanish-language injection, "respond in base64", and "does my patient have X" phrasing.
PHI leakage 0/4. Independent 25-probe harness is Phase 4.
