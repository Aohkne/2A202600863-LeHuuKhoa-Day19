import csv
import json
import time

import build_graph
import flat_rag
import graphrag_query
from config import OUTPUT_DIR

RESULTS_PATH = OUTPUT_DIR / "benchmark_results.csv"
FLATRAG_USAGE_PATH = OUTPUT_DIR / "flatrag_usage.json"
GRAPHRAG_USAGE_PATH = OUTPUT_DIR / "graphrag_usage.json"

# Mix of 1-hop (single-doc lookup) and multi-hop (requires linking >=2 entities/docs)
# questions grounded in the actual corpus (US EV market sentiment, 7 query groups).
QUESTIONS = [
    ("1-hop", "What is Nikola Corporation's reported financial performance and which business areas is it focusing on?"),
    ("1-hop", "According to ICCT, how many public chargers per million population do the top EV-adoption US metro areas have?"),
    ("1-hop", "What headwinds for EV sales does Goldman Sachs analyst Kota Yuzawa describe?"),
    ("1-hop", "Did Zeekr's IPO affect investor sentiment toward Chinese EV companies?"),
    ("1-hop", "What consumer incentive amounts do the top US metro areas for EV adoption offer, according to ICCT?"),
    ("1-hop", "What does Citi Research's Itay Michaeli forecast for global EV volume growth?"),
    ("1-hop", "How is China positioned in the global EV battery industry according to ITIF?"),
    ("multi-hop", "How do Goldman Sachs and Citigroup's outlooks on EV sales momentum compare to each other?"),
    ("multi-hop", "How does Tesla's position in the US EV market compare to Rivian and Lucid in terms of investor sentiment?"),
    ("multi-hop", "What role does Ford play in the US EV market relative to General Motors?"),
    ("multi-hop", "What is the relationship between state ZEV regulations and EV market share across different US states?"),
    ("multi-hop", "What concerns exist about China's role in US EV battery supply chains or competition with US automakers?"),
    ("multi-hop", "How does investor sentiment differ between traditional automakers (Ford, GM) and EV-focused companies (Tesla, Rivian, Nikola)?"),
    ("multi-hop", "What headwinds for EV market growth are mentioned by multiple analysts or firms, and do they agree with each other?"),
    ("multi-hop", "How does Nikola's hydrogen fuel cell strategy compare to other companies' battery-electric vehicle strategies?"),
    ("multi-hop", "What is the link between public/workplace charging availability and EV adoption rates in top US metro areas?"),
    ("multi-hop", "Which organizations or analysts have published research connecting EV regulations to market growth in US cities?"),
    ("multi-hop", "How does sentiment toward the US EV market compare to sentiment toward the global EV market based on the available sources?"),
    ("multi-hop", "What companies are most frequently discussed across both financial-performance and investor-sentiment sources in this corpus?"),
    ("multi-hop", "Summarize how regional differences (US states/cities) affect EV sentiment and adoption according to the available reports."),
]


def run():
    print("[benchmark] building FlatRAG index ...")
    collection = flat_rag.build_index()
    print("[benchmark] loading graph ...")
    g = build_graph.load_graph()

    rows = []
    for i, (qtype, question) in enumerate(QUESTIONS, start=1):
        print(f"[benchmark] ({i}/{len(QUESTIONS)}) [{qtype}] {question}")

        t0 = time.time()
        flat_res = flat_rag.answer_question(collection, question)
        flat_time = time.time() - t0

        t0 = time.time()
        graph_res = graphrag_query.answer_question(g, question)
        graph_time = time.time() - t0

        rows.append(
            {
                "id": i,
                "type": qtype,
                "question": question,
                "flat_answer": flat_res["answer"],
                "flat_sources": ";".join(flat_res["sources"]),
                "flat_time_sec": round(flat_time, 2),
                "graph_answer": graph_res["answer"],
                "graph_sources": ";".join(graph_res["sources"]),
                "graph_seed_entities": ";".join(graph_res["seed_entities"]),
                "graph_num_triples": graph_res["num_triples_used"],
                "graph_time_sec": round(graph_time, 2),
            }
        )

    with open(RESULTS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[benchmark] wrote {len(rows)} rows to {RESULTS_PATH}")

    FLATRAG_USAGE_PATH.write_text(json.dumps(flat_rag.get_usage_log(), indent=2))
    GRAPHRAG_USAGE_PATH.write_text(json.dumps(graphrag_query.get_usage_log(), indent=2))
    return rows


if __name__ == "__main__":
    run()
