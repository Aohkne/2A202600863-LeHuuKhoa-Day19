import json
import time

import chromadb

from config import OUTPUT_DIR, chat, embed
from preprocess import load_corpus

CHROMA_DIR = OUTPUT_DIR / "chroma_db"
COLLECTION_NAME = "ev_corpus_flat"
CHUNK_CHARS = 800  # kept well under the embedding model's 512-token input limit
CHUNK_OVERLAP = 100
TOP_K = 5
EMBED_BATCH = 16
INDEX_USAGE_PATH = OUTPUT_DIR / "flatrag_index_usage.json"

_usage_log: list[dict] = []


def get_usage_log() -> list[dict]:
    return _usage_log


def _chunk_text(text: str, doc_id: str) -> list[tuple[str, str]]:
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        chunks.append((f"{doc_id}_chunk{idx}", text[start:end]))
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
        idx += 1
    return chunks


def build_index(force: bool = False):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        if not force:
            return client.get_collection(COLLECTION_NAME)
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(COLLECTION_NAME)
    docs = load_corpus()

    all_ids, all_texts, all_metas = [], [], []
    for doc in docs:
        for chunk_id, chunk_text in _chunk_text(doc.content, doc.doc_id):
            all_ids.append(chunk_id)
            all_texts.append(chunk_text)
            all_metas.append({"doc_id": doc.doc_id, "title": doc.title, "link": doc.link})

    for i in range(0, len(all_texts), EMBED_BATCH):
        batch_texts = all_texts[i : i + EMBED_BATCH]
        start = time.time()
        vectors, usage = embed(batch_texts, input_type="passage")
        _usage_log.append({"stage": "flatrag_index", **(usage.model_dump() if usage else {}), "elapsed_sec": time.time() - start})
        collection.add(
            ids=all_ids[i : i + EMBED_BATCH],
            embeddings=vectors,
            documents=batch_texts,
            metadatas=all_metas[i : i + EMBED_BATCH],
        )
        print(f"[flat_rag] indexed {min(i + EMBED_BATCH, len(all_texts))}/{len(all_texts)} chunks")

    INDEX_USAGE_PATH.write_text(json.dumps([r for r in _usage_log if r["stage"] == "flatrag_index"], indent=2))

    print(f"[flat_rag] built index with {len(all_texts)} chunks from {len(docs)} docs")
    return collection


def retrieve(collection, question: str, k: int = TOP_K):
    start = time.time()
    vectors, usage = embed([question], input_type="query")
    _usage_log.append({"stage": "flatrag_query_embed", **(usage.model_dump() if usage else {}), "elapsed_sec": time.time() - start})
    result = collection.query(query_embeddings=vectors, n_results=k)
    return list(zip(result["documents"][0], result["metadatas"][0]))


def answer_question(collection, question: str) -> dict:
    start = time.time()
    passages = retrieve(collection, question)
    context = "\n\n".join(f"[{m['doc_id']}] {m['title']}\n{text}" for text, m in passages)

    messages = [
        {
            "role": "system",
            "content": "Answer the question using ONLY the provided context passages. "
            "If the context does not contain the answer, say you don't know. Cite doc_ids you used.",
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    resp = chat(messages)
    elapsed = time.time() - start
    usage = resp.usage.model_dump() if resp.usage else {}
    _usage_log.append({"stage": "flatrag_query_answer", **usage, "elapsed_sec": elapsed})

    return {
        "answer": resp.choices[0].message.content,
        "sources": sorted({m["doc_id"] for _, m in passages}),
        "elapsed_sec": elapsed,
    }


if __name__ == "__main__":
    coll = build_index()
    res = answer_question(coll, "What is Goldman Sachs's view on US EV sales trends?")
    print(res["answer"])
    print("sources:", res["sources"])
