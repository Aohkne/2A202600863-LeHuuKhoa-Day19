import json
import pickle
import re
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import networkx as nx

from config import OUTPUT_DIR

GRAPH_PICKLE_PATH = OUTPUT_DIR / "graph.pickle"
GRAPH_PNG_PATH = OUTPUT_DIR / "graph_visualization.png"

_SUFFIX_RE = re.compile(
    r"\s*[,]?\s*\b(inc|incorporated|corp|corporation|co|ltd|llc|plc|company)\.?\s*$",
    re.IGNORECASE,
)

TYPE_COLORS = {
    "COMPANY": "#1f77b4",
    "PERSON": "#ff7f0e",
    "ORG": "#2ca02c",
    "REGION": "#d62728",
    "METRIC": "#9467bd",
    "DATE": "#8c564b",
    "PRODUCT": "#e377c2",
    "EVENT": "#7f7f7f",
}


def normalize_entity(name: str) -> str:
    """Collapse superficial naming variants ("Tesla" / "Tesla, Inc.") onto one key.

    Without this, the same real-world entity becomes multiple disconnected nodes,
    which fragments the graph and makes 2-hop traversal silently miss edges.
    """
    s = name.strip().lower()
    s = s.replace("’", "'")
    s = _SUFFIX_RE.sub("", s)
    s = re.sub(r"[.,]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _pick_label(variants: Counter) -> str:
    # Prefer the most frequent surface form; ties broken by shortest string.
    best = sorted(variants.items(), key=lambda kv: (-kv[1], len(kv[0])))
    return best[0][0]


def build_graph(triples: list[dict]) -> nx.MultiDiGraph:
    label_variants: dict[str, Counter] = defaultdict(Counter)
    type_votes: dict[str, Counter] = defaultdict(Counter)
    edge_sources: dict[tuple, set] = defaultdict(set)
    edge_attrs: dict[tuple, dict] = {}

    for t in triples:
        subj_key = normalize_entity(t["subject"])
        obj_key = normalize_entity(t["object"])
        if not subj_key or not obj_key or subj_key == obj_key:
            continue
        label_variants[subj_key][t["subject"]] += 1
        label_variants[obj_key][t["object"]] += 1
        type_votes[subj_key][t.get("subject_type", "ORG")] += 1
        type_votes[obj_key][t.get("object_type", "ORG")] += 1

        edge_key = (subj_key, obj_key, t["predicate"])
        edge_sources[edge_key].add(t.get("source_doc", ""))
        edge_attrs[edge_key] = t

    g = nx.MultiDiGraph()
    for key, variants in label_variants.items():
        g.add_node(
            key,
            label=_pick_label(variants),
            type=type_votes[key].most_common(1)[0][0],
        )

    for (subj_key, obj_key, predicate), docs in edge_sources.items():
        g.add_edge(
            subj_key,
            obj_key,
            predicate=predicate,
            source_docs=sorted(d for d in docs if d),
            source_link=edge_attrs[(subj_key, obj_key, predicate)].get("source_link", ""),
        )
    return g


def save_graph(g: nx.MultiDiGraph) -> None:
    with open(GRAPH_PICKLE_PATH, "wb") as f:
        pickle.dump(g, f)


def load_graph() -> nx.MultiDiGraph:
    with open(GRAPH_PICKLE_PATH, "rb") as f:
        return pickle.load(f)


def visualize_graph(g: nx.MultiDiGraph, max_nodes: int = 120) -> None:
    """Render the graph (or its highest-degree subset, for legibility) to PNG."""
    if g.number_of_nodes() > max_nodes:
        top_nodes = [n for n, _ in sorted(g.degree(), key=lambda x: -x[1])[:max_nodes]]
        sub = g.subgraph(top_nodes).copy()
        title_suffix = f" (top {max_nodes} nodes by degree, of {g.number_of_nodes()} total)"
    else:
        sub = g
        title_suffix = ""

    plt.figure(figsize=(22, 16))
    pos = nx.spring_layout(sub, k=0.6, seed=42, iterations=50)

    node_colors = [TYPE_COLORS.get(sub.nodes[n].get("type", ""), "#cccccc") for n in sub.nodes]
    node_sizes = [200 + 80 * sub.degree(n) for n in sub.nodes]
    nx.draw_networkx_nodes(sub, pos, node_color=node_colors, node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_edges(sub, pos, alpha=0.25, arrows=True, arrowsize=8, connectionstyle="arc3,rad=0.05")

    labels = {n: sub.nodes[n].get("label", n) for n in sub.nodes}
    nx.draw_networkx_labels(sub, pos, labels=labels, font_size=7)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=10, label=etype)
        for etype, color in TYPE_COLORS.items()
        if any(sub.nodes[n].get("type") == etype for n in sub.nodes)
    ]
    plt.legend(handles=legend_handles, loc="upper left", fontsize=9)
    plt.title(f"GraphRAG Knowledge Graph — US EV Market Corpus{title_suffix}")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(GRAPH_PNG_PATH, dpi=150)
    plt.close()
    print(f"[build_graph] saved visualization to {GRAPH_PNG_PATH}")


def run() -> nx.MultiDiGraph:
    triples_path = OUTPUT_DIR / "triples.json"
    cache = json.loads(triples_path.read_text())
    triples = [t for doc_id in cache for t in cache[doc_id]]

    g = build_graph(triples)
    print(f"[build_graph] {g.number_of_nodes()} nodes, {g.number_of_edges()} edges from {len(triples)} triples")
    save_graph(g)
    visualize_graph(g)
    return g


if __name__ == "__main__":
    run()
