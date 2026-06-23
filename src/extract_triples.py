import json
import re
import time

from config import OUTPUT_DIR, chat
from preprocess import Doc, load_corpus

TRIPLES_PATH = OUTPUT_DIR / "triples.json"
USAGE_PATH = OUTPUT_DIR / "extraction_usage.json"

ENTITY_TYPES = ["COMPANY", "PERSON", "ORG", "REGION", "METRIC", "DATE", "PRODUCT", "EVENT"]

SYSTEM_PROMPT = f"""You are an information extraction system for a knowledge graph.
Given an article, extract factual relations as (subject, predicate, object) triples
about companies, people, organizations, financial metrics, regions, dates, products and events.

Rules:
- Output ONLY a raw JSON array, no prose, no markdown code fences.
- Each item: {{"subject": str, "subject_type": one of {ENTITY_TYPES}, "predicate": SHORT_UPPER_SNAKE_CASE, "object": str, "object_type": one of {ENTITY_TYPES}}}.
- subject/object must be concise canonical entity names (e.g. "Tesla", not "Tesla Inc. (NASDAQ: TSLA)").
- Distinguish nodes (named entities) from plain attributes: only extract things that could be reused as
  a node elsewhere (a company, person, org, region, date, named metric/event), not arbitrary adjectives.
- Extract at most 15 of the most important triples. If nothing extractable, return [].
"""


def _parse_json_array(text: str) -> list[dict]:
    text = text.strip()
    text = re.sub(r"^```(json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON array found in: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def extract_doc_triples(doc: Doc) -> tuple[list[dict], dict]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": doc.extraction_text},
    ]
    start = time.time()
    resp = chat(messages)
    elapsed = time.time() - start
    usage = resp.usage.model_dump() if resp.usage else {}
    usage["elapsed_sec"] = elapsed

    content = resp.choices[0].message.content or ""
    try:
        triples = _parse_json_array(content)
    except (ValueError, json.JSONDecodeError) as e:
        print(f"[extract_triples] {doc.doc_id}: parse failed ({e}), retrying once")
        resp = chat(messages + [{"role": "assistant", "content": content}, {"role": "user", "content": "That was not a valid JSON array. Reply with ONLY the JSON array."}])
        usage2 = resp.usage.model_dump() if resp.usage else {}
        usage["completion_tokens"] = usage.get("completion_tokens", 0) + usage2.get("completion_tokens", 0)
        usage["prompt_tokens"] = usage.get("prompt_tokens", 0) + usage2.get("prompt_tokens", 0)
        usage["total_tokens"] = usage.get("total_tokens", 0) + usage2.get("total_tokens", 0)
        try:
            triples = _parse_json_array(resp.choices[0].message.content or "")
        except (ValueError, json.JSONDecodeError) as e2:
            print(f"[extract_triples] {doc.doc_id}: giving up ({e2})")
            triples = []

    for t in triples:
        t["source_doc"] = doc.doc_id
        t["source_link"] = doc.link
    return triples, usage


def run(force: bool = False) -> list[dict]:
    docs = load_corpus()

    cache: dict[str, list[dict]] = {}
    if TRIPLES_PATH.exists() and not force:
        cache = json.loads(TRIPLES_PATH.read_text())

    usage_log = []
    if USAGE_PATH.exists() and not force:
        usage_log = json.loads(USAGE_PATH.read_text())

    for doc in docs:
        if doc.doc_id in cache:
            continue
        print(f"[extract_triples] extracting {doc.doc_id} ...")
        triples, usage = extract_doc_triples(doc)
        cache[doc.doc_id] = triples
        usage_log.append({"doc_id": doc.doc_id, **usage})
        TRIPLES_PATH.write_text(json.dumps(cache, indent=2))
        USAGE_PATH.write_text(json.dumps(usage_log, indent=2))
        print(f"[extract_triples] {doc.doc_id}: {len(triples)} triples")

    all_triples = [t for doc_id in cache for t in cache[doc_id]]
    print(f"[extract_triples] total: {len(all_triples)} triples from {len(cache)} docs")
    return all_triples


if __name__ == "__main__":
    run()
