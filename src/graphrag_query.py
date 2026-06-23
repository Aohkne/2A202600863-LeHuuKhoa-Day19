import json
import re
import time
from difflib import get_close_matches

import networkx as nx

from build_graph import load_graph, normalize_entity
from config import chat

MAX_HOPS = 2
MAX_CONTEXT_TRIPLES = 60
FUZZY_CUTOFF = 0.85

_usage_log: list[dict] = []


def get_usage_log() -> list[dict]:
    return _usage_log


def extract_question_entities(question: str) -> list[str]:
    """Ask the LLM which named entities (companies, people, orgs, regions...) appear
    in the question, so we know which graph nodes to anchor the traversal on."""
    messages = [
        {
            "role": "system",
            "content": "Extract the SPECIFIC named entities (named companies, organizations, people, "
            "named/specific regions, products) mentioned in the user's question, to use as anchors for "
            "graph lookup. Do NOT include generic topic words or broad terms like 'US', 'EV', 'EVs', "
            "'electric vehicle', 'market', 'industry' on their own — only specific proper names "
            "(e.g. 'Tesla', 'Goldman Sachs', 'California', 'Nikola Corporation'). "
            "Output ONLY a raw JSON array of strings, no prose. If none, return [].",
        },
        {"role": "user", "content": question},
    ]
    start = time.time()
    resp = chat(messages, max_tokens=512)
    elapsed = time.time() - start
    usage = resp.usage.model_dump() if resp.usage else {}
    _usage_log.append({"stage": "graphrag_entity_extraction", **usage, "elapsed_sec": elapsed})

    content = (resp.choices[0].message.content or "").strip()
    content = re.sub(r"^```(json)?|```$", "", content, flags=re.MULTILINE).strip()
    start_idx, end_idx = content.find("["), content.rfind("]")
    try:
        return json.loads(content[start_idx : end_idx + 1])
    except (ValueError, json.JSONDecodeError):
        return []


def match_nodes(g: nx.MultiDiGraph, entity_names: list[str]) -> list[str]:
    """Map free-text entity mentions onto graph node keys via exact/substring/fuzzy match."""
    all_keys = list(g.nodes)
    matched = []
    for name in entity_names:
        key = normalize_entity(name)
        if len(key) < 3:
            continue
        if key in g.nodes:
            matched.append(key)
            continue
        key_tokens = set(key.split())
        substr_hits = [
            k for k in all_keys
            if key_tokens and (key_tokens <= set(k.split()) or set(k.split()) <= key_tokens)
        ]
        if substr_hits:
            matched.append(min(substr_hits, key=len))
            continue
        close = get_close_matches(key, all_keys, n=1, cutoff=FUZZY_CUTOFF)
        if close:
            matched.append(close[0])
    return list(dict.fromkeys(matched))


def traverse(g: nx.MultiDiGraph, seed_keys: list[str], hops: int = MAX_HOPS) -> list[dict]:
    """BFS outward from each seed node up to `hops`, collecting all edges among visited nodes."""
    visited = set(seed_keys)
    frontier = set(seed_keys)
    undirected = g.to_undirected(as_view=True)
    for _ in range(hops):
        next_frontier = set()
        for node in frontier:
            if node in undirected:
                next_frontier |= set(undirected.neighbors(node))
        next_frontier -= visited
        visited |= next_frontier
        frontier = next_frontier

    triples = []
    for u, v, data in g.edges(visited, data=True):
        if v in visited:
            triples.append(
                {
                    "subject": g.nodes[u].get("label", u),
                    "predicate": data.get("predicate", ""),
                    "object": g.nodes[v].get("label", v),
                    "source_docs": data.get("source_docs", []),
                }
            )
    return triples[:MAX_CONTEXT_TRIPLES]


def textualize(triples: list[dict]) -> str:
    lines = []
    for t in triples:
        docs = ",".join(t["source_docs"][:3])
        lines.append(f"- {t['subject']} {t['predicate']} {t['object']} (source: {docs})")
    return "\n".join(lines)


def answer_question(g: nx.MultiDiGraph, question: str) -> dict:
    overall_start = time.time()
    entity_names = extract_question_entities(question)
    seed_keys = match_nodes(g, entity_names)
    triples = traverse(g, seed_keys) if seed_keys else []
    context = textualize(triples)

    messages = [
        {
            "role": "system",
            "content": "Answer the question using ONLY the provided knowledge graph facts below. "
            "If the facts do not contain the answer, say you don't know. Cite the source doc ids you used.",
        },
        {"role": "user", "content": f"Knowledge graph facts:\n{context or '(none found)'}\n\nQuestion: {question}"},
    ]
    resp = chat(messages)
    usage = resp.usage.model_dump() if resp.usage else {}
    _usage_log.append({"stage": "graphrag_query_answer", **usage, "elapsed_sec": time.time() - overall_start})

    all_docs = sorted({d for t in triples for d in t["source_docs"]})
    return {
        "answer": resp.choices[0].message.content,
        "sources": all_docs,
        "seed_entities": seed_keys,
        "num_triples_used": len(triples),
        "elapsed_sec": time.time() - overall_start,
    }


if __name__ == "__main__":
    g = load_graph()
    res = answer_question(g, "What is Goldman Sachs's view on US EV sales trends?")
    print(res["answer"])
    print("seeds:", res["seed_entities"], "sources:", res["sources"])
