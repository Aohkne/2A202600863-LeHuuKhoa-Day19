# Evaluation Notes — FlatRAG vs GraphRAG (20-question benchmark)

Full raw results: `outputs/benchmark_results.csv`. Findings below were verified by reading the
actual cited source `doc_*.txt` files, not assumed from the LLM's own claims.

## Cases where GraphRAG outperformed FlatRAG

### Q1 — Nikola Corporation financial performance (real multi-doc synthesis, not hallucination)

- **FlatRAG** retrieved only `doc_20` and reported Nikola's Q1 2023 operating update (truck
  deliveries, strategic refocus). It did not mention any valuation figures.
- **GraphRAG** anchored on the merged `nikola` node (18 triples from 4 docs) and additionally
  surfaced "$35M cash + 20.6M shares from the Iveco stake sale" (from `doc_20`) **and** "~US$34B
  valuation in June" (from `doc_24`, a separate *EV bubble* article that happens to also mention
  Nikola).
- Verified against source text: both numbers are genuinely about Nikola and correctly attributed —
  this is real cross-document aggregation enabled by entity merging in `build_graph.py`, not a
  fabricated/stitched fact. FlatRAG's top-k semantic search never retrieved `doc_24` because it is
  about the EV market in general, not Nikola specifically, so it lost this fact entirely.

### Q12 / Q7 — China battery supply chain (in the first benchmark run, before a re-run shuffled entity extraction)

- In an earlier run, GraphRAG's `china` node (degree 61, the single most-connected node in the
  graph) pulled together a quantified answer ("China produces ~65% of EV batteries and ~80% of
  cathodes", "export controls on gallium/germanium/antimony") sourced from **28 different docs**
  in one pass — something a top-k=5 FlatRAG retrieval structurally cannot do for a topic this
  spread out across the corpus.
- On the final re-run (after fixing the fuzzy-match bug below) the question-entity extractor did
  not surface "China" as an anchor for that exact question phrasing, and GraphRAG fell back to "I
  don't know" — see the limitation below. This run-to-run sensitivity is itself a finding.

## A real bug found and fixed during evaluation

`graphrag_query.py`'s fuzzy entity matcher (`difflib.get_close_matches`, cutoff 0.72) matched the
question entity **"Citigroup"** to the unrelated graph node **"Capital Group"** (an investment
fund family that appears in unrelated docs) — `SequenceMatcher` scores that pair at **0.727**,
just over the old threshold. This silently anchored Q8's traversal on the wrong company. Fixed by
raising `FUZZY_CUTOFF` to `0.85` and confirmed the false match disappears (Citigroup now correctly
matches nothing, since no `citigroup` node exists in the graph — see next finding).

## Main limitation observed: entity-anchored GraphRAG cannot answer "thematic" questions

8 of the 20 questions (mostly the multi-hop ones not centered on a specific company name — e.g.
"What is the relationship between state ZEV regulations and EV market share", "What headwinds are
mentioned by multiple analysts", "How does regional sentiment differ") got **zero seed entities**
from the question-entity-extraction step, because no single named company/person/org anchors the
question. With no seed, BFS traversal never starts and GraphRAG always answers "I don't know" —
even though the underlying triples needed to answer often exist in the graph (e.g. ZEV regulation
facts are present as triples on `region` nodes like "states with zev regulations").

FlatRAG has no such requirement — its embedding similarity search answered nearly all of these
correctly with specific cited figures (e.g. Q11's 5% vs 1.3% EV-share comparison, Q20's regional
charging-concern percentages). **This is the clearest, most reproducible weakness of the simple
entity-anchored GraphRAG design used here**: it is strictly better than FlatRAG only when the
question names an entity that exists in the graph; for cross-cutting/thematic questions, a
production GraphRAG would need a fallback such as community summaries or a hybrid
vector+graph retrieval step, neither of which this lab's scope covers.

## Secondary limitation: extraction-time entity canonicalization gaps

No `citigroup` node exists in the graph at all — source docs about Citigroup were extracted under
surface forms like "Citi Research" / "Citi", which `normalize_entity()`'s suffix-stripping does
not equate with "Citigroup" (these aren't simple corporate-suffix variants, they're genuinely
different surface names for the same org). This is a known gap of rule-based dedup vs. a
similarity- or LLM-based entity-resolution pass, which was out of scope for this lab but is the
natural next improvement.

## Cost/latency trade-off (see `outputs/cost_report.md` for full numbers)

GraphRAG pays one extra LLM call per query (question entity extraction, ~1.4s/~315 tokens avg) on
top of the answer call, vs. FlatRAG's single embed+answer. The extra call only pays for itself
when it successfully anchors the question to a graph entity.
