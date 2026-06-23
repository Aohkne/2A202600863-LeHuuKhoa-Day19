# Lab Day 19 — GraphRAG vs FlatRAG trên US EV Market Corpus

Pipeline GraphRAG hoàn chỉnh: Indexing (entity/relation extraction) → Graph Construction
(NetworkX) → Multi-hop Querying (BFS 2-hop) → Evaluation (so với FlatRAG/ChromaDB) → phân tích
chi phí. Theo yêu cầu `GUIDE.md`.

**LLM provider:** NVIDIA NIM (OpenAI-compatible endpoint) — `openai/gpt-oss-120b` cho chat,
`nvidia/nv-embedqa-e5-v5` cho embedding.

**Dataset thực tế:** `dataset/` chứa 70 file `doc_*.txt` — không phải ví dụ "Tech Company" trong
guide, mà là kết quả search thật về **thị trường xe điện (EV) ở Mỹ**: 7 nhóm query (sentiment,
hiệu quả tài chính, so sánh khu vực/quốc tế...) × 10 docs, với các thực thể là công ty (Tesla,
Ford, GM, Nikola, Rivian, Zeekr...), tổ chức phân tích (Goldman Sachs, Citi Research, ICCT,
ITIF...), người, số liệu tài chính, khu vực, mốc thời gian.

## Đồ thị tri thức đã xây dựng

![GraphRAG Knowledge Graph](outputs/graph_visualization.png)

- **872 nodes, 791 edges**, dựng từ **802 triples** trích ra từ **68/70 docs** (2 docs bị loại vì
  là PDF lỗi giải mã, xem `src/preprocess.py`).
- Phân loại theo `type`: METRIC (383), ORG (99), PRODUCT (97), EVENT (77), COMPANY (62), DATE (58),
  REGION (49), PERSON (47).
- Node có degree cao nhất: `China` (61), `United States` (40), `Tesla` (34), `Zeekr` (18),
  `Polestar` (17), `Citi Research` (16) — đúng như kỳ vọng với corpus về EV market.
- Hình trên chỉ vẽ 120 node có degree cao nhất (trong tổng 872) để dễ đọc; đồ thị đầy đủ ở
  `outputs/graph.pickle`.

## Những gì đã thực hiện

| Bước (theo GUIDE.md) | File | Mô tả |
|---|---|---|
| 1. Indexing (Entity/Relation Extraction) | `src/preprocess.py`, `src/extract_triples.py` | Parse 70 docs, loại docs garbled; gọi LLM (JSON mode) để trích triples `(subject, predicate, object)` kèm `subject_type`/`object_type`; cache vào `outputs/triples.json` |
| 2. Graph Construction | `src/build_graph.py` | Chuẩn hóa & khử trùng lặp entity (vd. "Tesla" / "Tesla, Inc." gộp 1 node); dựng `networkx.MultiDiGraph`; vẽ PNG bằng Matplotlib |
| 3. Querying | `src/graphrag_query.py`, `src/flat_rag.py` | **GraphRAG**: trích thực thể câu hỏi → match node → BFS 2-hop → textualize → trả lời. **FlatRAG**: chunk → embed → ChromaDB → similarity search top-k → trả lời |
| 4. Evaluation | `src/benchmark.py`, `src/cost_report.py` | 20 câu hỏi benchmark (mix 1-hop/multi-hop) chạy trên cả 2 pipeline; tổng hợp token usage & thời gian |
| Tổng hợp | `notebooks/lab19_graphrag.ipynb` | Notebook chạy lại toàn bộ pipeline, hiển thị ảnh đồ thị, bảng so sánh, cost report (đã execute, không lỗi) |

## Kết quả benchmark (20 câu hỏi)

Bảng đầy đủ: [`outputs/benchmark_results.csv`](outputs/benchmark_results.csv). Phân tích định
tính chi tiết, đã verify lại với nguồn gốc thật: [`outputs/evaluation_notes.md`](outputs/evaluation_notes.md).

Tóm tắt các phát hiện chính:

- **GraphRAG thắng rõ khi câu hỏi neo vào 1 thực thể cụ thể có trong graph** — ví dụ câu hỏi về
  Nikola Corporation: GraphRAG tổng hợp đúng 2 fact tài chính từ **2 doc khác nhau** (`doc_20`:
  thương vụ bán cổ phần $35M + 20.6M cổ phần cho Iveco; `doc_24`: định giá ~$34B vào tháng 6) nhờ
  gộp node thực thể "Nikola" — đã verify cả 2 số liệu là thật, không phải hallucination. FlatRAG
  chỉ thấy được `doc_20`.
- **Một bug thật đã phát hiện và sửa trong lúc evaluate**: fuzzy entity-matching (ngưỡng 0.72)
  từng khớp nhầm "Citigroup" → "Capital Group" (similarity ratio 0.727, vừa vượt ngưỡng cũ). Đã
  nâng ngưỡng lên 0.85 và chạy lại toàn bộ benchmark để xác nhận hết lỗi.
- **Hạn chế chính của GraphRAG (8/20 câu, toàn bộ là multi-hop "thematic")**: các câu hỏi không
  nêu tên thực thể cụ thể (vd: "mối liên hệ giữa quy định ZEV và thị phần EV theo từng bang",
  "headwinds được nhiều analyst cùng nhắc đến") khiến bước trích thực thể không tìm được seed
  node → GraphRAG luôn trả "I don't know", dù triples cần thiết thực ra có trong graph. FlatRAG
  vẫn trả lời đúng các câu này nhờ similarity search không cần entity anchor — đây là điểm yếu rõ
  ràng nhất của kiến trúc GraphRAG neo-theo-entity đơn giản dùng trong lab này.

## Chi phí (Token usage & thời gian)

Báo cáo đầy đủ: [`outputs/cost_report.md`](outputs/cost_report.md).

| Stage | Calls | Total tokens | Total time |
|---|---|---|---|
| Indexing — trích triples (68 docs) | 68 | 321,956 | 1004.0s |
| Indexing — embed FlatRAG (2132 chunks) | 134 | 369,308 | 119.9s |
| Query — FlatRAG (20 câu) | 40 | 29,234 | 97.7s |
| Query — GraphRAG (20 câu) | 40 | 19,100 | 96.0s |

Indexing (one-off) tốn tổng **~1124s, ~691k tokens**. Query trung bình **~4.9s/câu** cho cả 2
pipeline — GraphRAG trả thêm 1 LLM call/câu (trích thực thể câu hỏi) nhưng bù lại bằng context
multi-hop, nên tổng thời gian/token mỗi câu tương đương FlatRAG.

## Cấu trúc project

```
.env / .env.example        # NVIDIA NIM credentials (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, EMBED_MODEL)
requirements.txt
dataset/                   # 70 docs gốc (US EV market search results)
src/
  config.py                # client NVIDIA NIM (OpenAI-compatible)
  preprocess.py             # parse + lọc docs garbled
  extract_triples.py        # LLM entity/relation extraction -> outputs/triples.json
  build_graph.py            # dedup + NetworkX graph + visualization PNG
  graphrag_query.py         # multi-hop query pipeline (2-hop BFS)
  flat_rag.py               # ChromaDB vector-search pipeline
  benchmark.py              # 20 câu hỏi, chạy cả 2 pipeline -> outputs/benchmark_results.csv
  cost_report.py            # tổng hợp token/thời gian -> outputs/cost_report.md
notebooks/
  lab19_graphrag.ipynb      # notebook tổng hợp (đã execute sẵn)
outputs/                   # tất cả artifacts: triples.json, graph.pickle, graph_visualization.png,
                            # benchmark_results.csv, cost_report.md, evaluation_notes.md, chroma_db/
```

## Cách chạy lại

```bash
pip install -r requirements.txt
# .env đã có sẵn LLM_BASE_URL / LLM_API_KEY / LLM_MODEL / EMBED_MODEL

cd src
python3 extract_triples.py   # cache sẵn trong outputs/triples.json, chạy lại sẽ skip docs đã có
python3 build_graph.py       # outputs/graph.pickle + outputs/graph_visualization.png
python3 flat_rag.py          # build ChromaDB index (cache trong outputs/chroma_db/)
python3 benchmark.py         # outputs/benchmark_results.csv (gọi lại LLM cho cả 20 câu x 2 pipeline)
python3 cost_report.py       # outputs/cost_report.md

# hoặc mở notebooks/lab19_graphrag.ipynb để chạy/tái hiện toàn bộ pipeline kèm hiển thị trực quan
```
