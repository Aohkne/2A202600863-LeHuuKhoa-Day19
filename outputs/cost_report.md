# Cost & Time Report

## Per-stage breakdown

| Stage | Calls | Prompt tok | Completion tok | Total tok | Total time (s) | Avg s/call |
|---|---|---|---|---|---|---|
| indexing_extraction (triples) | 68 | 171335 | 150621 | 321956 | 1004.0 | 14.77 |
| flatrag_index | 134 | 369308 | 0 | 369308 | 119.9 | 0.89 |
| flatrag_query_embed | 20 | 477 | 0 | 477 | 8.9 | 0.45 |
| flatrag_query_answer | 20 | 21040 | 7717 | 28757 | 88.8 | 4.44 |
| graphrag_entity_extraction | 20 | 4024 | 2073 | 6097 | 30.5 | 1.53 |
| graphrag_query_answer | 20 | 9902 | 3101 | 13003 | 65.5 | 3.27 |

## Indexing vs Querying summary

- **Indexing time** (triple extraction + FlatRAG embedding, one-off): 1123.9s, 691264 tokens
- **FlatRAG query time**, total over 20 benchmark questions: 97.7s (avg 4.88s/question)
- **GraphRAG query time**, total over 20 benchmark questions: 96.0s (avg 4.8s/question)

GraphRAG spends an extra LLM call per question (entity extraction from the question) before answering, so its per-query latency is expected to be higher than FlatRAG's single embed+answer call; the trade-off is the multi-hop context it can assemble that FlatRAG's similarity search alone cannot.