import json

from config import OUTPUT_DIR

EXTRACTION_USAGE_PATH = OUTPUT_DIR / "extraction_usage.json"
FLATRAG_INDEX_USAGE_PATH = OUTPUT_DIR / "flatrag_index_usage.json"
FLATRAG_USAGE_PATH = OUTPUT_DIR / "flatrag_usage.json"
GRAPHRAG_USAGE_PATH = OUTPUT_DIR / "graphrag_usage.json"
REPORT_PATH = OUTPUT_DIR / "cost_report.md"


def _load(path):
    return json.loads(path.read_text()) if path.exists() else []


def _summarize(stage_name: str, records: list[dict]) -> dict:
    n = len(records)
    prompt = sum(r.get("prompt_tokens", 0) or 0 for r in records)
    completion = sum(r.get("completion_tokens", 0) or 0 for r in records)
    total = sum(r.get("total_tokens", 0) or 0 for r in records)
    elapsed = sum(r.get("elapsed_sec", 0) or 0 for r in records)
    return {
        "stage": stage_name,
        "calls": n,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "elapsed_sec": round(elapsed, 1),
        "avg_sec_per_call": round(elapsed / n, 2) if n else 0,
    }


def run():
    extraction = _load(EXTRACTION_USAGE_PATH)
    flatrag_index = _load(FLATRAG_INDEX_USAGE_PATH)
    flatrag = _load(FLATRAG_USAGE_PATH)
    graphrag = _load(GRAPHRAG_USAGE_PATH)

    flat_by_stage = {"flatrag_index": flatrag_index}
    for r in flatrag:
        flat_by_stage.setdefault(r["stage"], []).append(r)
    graph_by_stage = {}
    for r in graphrag:
        graph_by_stage.setdefault(r["stage"], []).append(r)

    summaries = [_summarize("indexing_extraction (triples)", extraction)]
    for stage, records in flat_by_stage.items():
        summaries.append(_summarize(stage, records))
    for stage, records in graph_by_stage.items():
        summaries.append(_summarize(stage, records))

    indexing_stages = {"indexing_extraction (triples)", "flatrag_index"}
    query_stages = {"flatrag_query_embed", "flatrag_query_answer", "graphrag_entity_extraction", "graphrag_query_answer"}

    indexing_time = sum(s["elapsed_sec"] for s in summaries if s["stage"] in indexing_stages)
    indexing_tokens = sum(s["total_tokens"] for s in summaries if s["stage"] in indexing_stages)
    flat_query_time = sum(s["elapsed_sec"] for s in summaries if s["stage"] in {"flatrag_query_embed", "flatrag_query_answer"})
    graph_query_time = sum(s["elapsed_sec"] for s in summaries if s["stage"] in {"graphrag_entity_extraction", "graphrag_query_answer"})
    n_questions = max((s["calls"] for s in summaries if s["stage"] == "graphrag_query_answer"), default=0)

    lines = ["# Cost & Time Report\n", "## Per-stage breakdown\n"]
    lines.append("| Stage | Calls | Prompt tok | Completion tok | Total tok | Total time (s) | Avg s/call |")
    lines.append("|---|---|---|---|---|---|---|")
    for s in summaries:
        lines.append(
            f"| {s['stage']} | {s['calls']} | {s['prompt_tokens']} | {s['completion_tokens']} | "
            f"{s['total_tokens']} | {s['elapsed_sec']} | {s['avg_sec_per_call']} |"
        )

    lines.append("\n## Indexing vs Querying summary\n")
    lines.append(f"- **Indexing time** (triple extraction + FlatRAG embedding, one-off): {round(indexing_time, 1)}s, {indexing_tokens} tokens")
    if n_questions:
        lines.append(f"- **FlatRAG query time**, total over {n_questions} benchmark questions: {round(flat_query_time, 1)}s "
                      f"(avg {round(flat_query_time / n_questions, 2)}s/question)")
        lines.append(f"- **GraphRAG query time**, total over {n_questions} benchmark questions: {round(graph_query_time, 1)}s "
                      f"(avg {round(graph_query_time / n_questions, 2)}s/question)")
        lines.append(
            "\nGraphRAG spends an extra LLM call per question (entity extraction from the question) before "
            "answering, so its per-query latency is expected to be higher than FlatRAG's single embed+answer call; "
            "the trade-off is the multi-hop context it can assemble that FlatRAG's similarity search alone cannot."
        )

    REPORT_PATH.write_text("\n".join(lines))
    print(f"[cost_report] wrote {REPORT_PATH}")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
