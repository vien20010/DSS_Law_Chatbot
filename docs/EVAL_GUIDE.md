# Hướng dẫn: Pipeline đánh giá RAG bằng RAGAS (luật lao động)

Tài liệu này mô tả **các thành phần mới**, **những thay đổi so với code cũ**, **cách chạy**
và **cách đọc kết quả đo lường** cho phần đánh giá Baseline RAG vs Agentic RAG.

> Xem thêm: [eval_pipeline_plan.md](eval_pipeline_plan.md) (lý do thiết kế) ·
> [BAOCAO.md](BAOCAO.md) (báo cáo kết quả).

---

## 1. Tổng quan luồng

```
Dataset thangvip (HuggingFace)
        │
        ├─ Nhánh BỘ TEST  → lọc luật lao động → data/eval_qa.json (40 câu + ground_truth)
        │
        └─ Nhánh CORPUS   → ingest (chunk→embed→store) → vector_db_labor/ (178 điều/335 vectors)
                                        │
        (Baseline & Agentic RAG đọc corpus để trả lời 40 câu)
                                        │
                        ┌───────────────┴───────────────┐
                 Retrieval (Hit@K, MRR)          RAGAS (4 chỉ số)
```

Hai khái niệm cốt lõi:
- **Corpus** = kho tri thức hệ thống *tra cứu* để trả lời (`vector_db_labor/`).
- **Bộ test** = đề thi + đáp án mẫu để *chấm điểm* hệ thống (`data/eval_qa.json`).

---

## 2. Thành phần mới

### 2.1. Package dựng dữ liệu — `src/eval/dataset_builder/`

| File | Vai trò |
|---|---|
| `config.py` | Cấu hình: 2 luật được chọn, regex số hiệu/điều, lexicon lao động, đường dẫn |
| `fetch_hf.py` | Tải & cache dataset thangvip về `data/raw/thangvip.parquet` |
| `build_labor_eval.py` | Lọc luật lao động → normalize → dedup → sample cân bằng → ghi `eval_qa.json` |
| `ingest_labor_corpus.py` | Chunk + embed các điều luật → ghi vào ChromaDB `vector_db_labor/labor_law` |

### 2.2. Dữ liệu sinh ra

| File | Nội dung | Có commit? |
|---|---|---|
| `data/eval_qa.json` | 40 câu test (question + ground_truth + relevant_docs) | ✅ |
| `data/labor_eval_pool.json` | 537 câu pool đầy đủ (chưa sample) | ✅ |
| `data/eval_qa.legacy.json` | Backup bộ test cũ | ✅ |
| `data/eval_ragas_summary.csv` | Bảng trung bình 4 chỉ số RAGAS | ✅ |
| `data/raw/thangvip.parquet` | Cache dataset gốc (~20MB) | ❌ gitignore |
| `vector_db_labor/` | Vector database (~23MB) | ❌ gitignore |

### 2.3. Trực quan hóa & báo cáo

| File | Mô tả |
|---|---|
| `notebooks/make_report_notebook.py` | Generator dựng notebook từ kết quả |
| `notebooks/results_analysis.ipynb` | Notebook đã pre-render 3 biểu đồ + giải thích |
| `notebooks/results_analysis.html` | Bản HTML xem không cần Jupyter |
| `docs/figures/*.png` | Biểu đồ Hit@K & RAGAS cho báo cáo |

---

## 3. Những thay đổi so với code cũ

### 3.1. `src/retrieval/baseline_rag.py`
`LegalRAG.__init__` nhận thêm tham số **`db_path`** và **`collection_name`**, có thể ghi đè
qua **biến môi trường** — để eval trỏ tới corpus khác mà **không sửa app**:
```python
LegalRAG(db_path=..., collection_name=...)   # hoặc
os.environ["LEGAL_RAG_DB_PATH"]   = "vector_db_labor"
os.environ["LEGAL_RAG_COLLECTION"] = "labor_law"
```
Mặc định giữ nguyên `./vector_db` / `vietnamese_labor_law` → **tương thích ngược 100%**.

### 3.2. `src/eval/run_baseline_only.py`
Fix bug `UnboundLocalError`: khởi tạo `results = []` trước nhánh checkpoint (trước đây crash
khi chạy lần đầu chưa có file cache).

### 3.3. Môi trường (quan trọng)
`chromadb 1.5.9` trong venv **hỏng sẵn** (thiếu native binding cho Python 3.13) → đã hạ về
**`chromadb==0.5.23`** (pure-Python). Nếu setup lại máy khác:
```bash
pip install "chromadb==0.5.23"
```
Lưu ý: DB cũ `./vector_db` (tạo bởi 1.5.9) không đọc được với 0.5.23 — pipeline mới dùng
`vector_db_labor` nên không ảnh hưởng.

---

## 4. Cách chạy (end-to-end)

### Bước 0 — Chuẩn bị
```bash
source venv/bin/activate
export LEGAL_RAG_DB_PATH=vector_db_labor
export LEGAL_RAG_COLLECTION=labor_law
```
Cần `GOOGLE_API_KEY` trong `.env`.

### Bước 1 — Dựng bộ test + corpus
```bash
python -m src.eval.dataset_builder.fetch_hf              # tải dataset (1 lần)
python -m src.eval.dataset_builder.build_labor_eval --n 40   # -> data/eval_qa.json
python -m src.eval.dataset_builder.ingest_labor_corpus  # -> vector_db_labor/
```

### Bước 2 — Đo lường
```bash
python src/eval/measure_retrieval.py        # Hit@K, MRR
python src/eval/run_baseline_only.py        # cache đáp án Baseline
python src/eval/eval_ragas.py gather-baseline
python src/eval/eval_ragas.py gather-agent  # (lâu: agent gọi web mỗi câu)
python src/eval/eval_ragas.py eval          # chấm RAGAS + so sánh
```
Mẹo: đặt `EVAL_MAX_ITEMS=5` để chạy thử nhanh trước khi chạy full 40.

### Bước 3 — Trực quan hóa
```bash
python notebooks/make_report_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/results_analysis.ipynb
```

---

## 5. Đọc kết quả đo lường

### 5.1. Retrieval — tìm đúng điều luật? (`data/retrieval_metrics.csv`)
- **Hit@K**: tỷ lệ câu mà điều luật đúng nằm trong Top-K. Cao = tốt.
- **MRR**: trung bình 1/thứ-hạng kết quả đúng đầu tiên. 1.0 = luôn đứng #1.

### 5.2. RAGAS — chất lượng trả lời (`data/eval_ragas_results.csv`)
Mỗi chỉ số ∈ [0,1], cao = tốt:

| Chỉ số | Hỏi điều gì? |
|---|---|
| `faithfulness` | Trả lời có bám context (không bịa)? |
| `answer_relevancy` | Trả lời có đúng trọng tâm câu hỏi? |
| `context_precision` | Context lấy về có sạch/đúng? |
| `context_recall` | Context có đủ để dựng đáp án chuẩn? |

### 5.3. Kết quả hiện tại (40 câu)

| Chỉ số | Baseline | Agentic |
|---|---|---|
| Hit@1 / MRR | 87.5% / 0.90 | — |
| faithfulness | 0.75 | 0.13 * |
| answer_relevancy | 0.82 | 0.77 |
| context_precision | 0.90 | 0.85 |
| context_recall | 0.87 | 0.83 |

\* Agentic faithfulness thấp là **hiện vật đo lường**: khối "kiểm chứng thực tế" lấy từ web,
không nằm trong `retrieved_contexts` (chỉ có chunk luật) → bị chấm là "không trung thực".
Chi tiết + hướng khắc phục xem [BAOCAO.md](BAOCAO.md) §5.

---

## 6. Ghi chú tái tạo trên máy khác
1. `pip install -r requirements.txt` rồi `pip install "chromadb==0.5.23" matplotlib seaborn jupyter`
2. Tạo `.env` với `GOOGLE_API_KEY`
3. Chạy lần lượt Bước 1 → 2 → 3 ở trên (parquet & vector_db_labor không có trong git, sẽ được
   tạo lại tự động).
