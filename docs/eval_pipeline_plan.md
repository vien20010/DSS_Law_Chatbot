# Plan: Pipeline trích xuất luật lao động → Eval bằng RAGAS

> Mục tiêu: Xây bộ test (`question` + `ground_truth`) cho **Luật Lao động Việt Nam** từ các
> dataset công khai trên HuggingFace, rồi chạy đánh giá Baseline RAG vs Agentic RAG bằng RAGAS.

## 0. TL;DR

- **Nguồn chính:** [`thangvip/vietnamese-legal-qa`](https://huggingface.co/datasets/thangvip/vietnamese-legal-qa) — mỗi row vừa là corpus (`article_content`) vừa là test case (`generated_qa_pairs`).
- **Nguồn bổ sung (pha 2):** [`YuITC/Vietnamese-Legal-Documents`](https://huggingface.co/datasets/YuITC/Vietnamese-Legal-Documents) — dùng cho retrieval/context.
- **Chiến lược coverage (Hướng B):** ingest luôn `article_content` của subset lao động vào ChromaDB → test set và corpus tự nhất quán → mọi metric (Hit@K, context_recall, faithfulness) đo được công bằng.

## 1. Bối cảnh & vấn đề

|               | DB hiện tại (`dataset_luat_lao_dong.csv`)                                                | thangvip / YuITC                                                  |
| ------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| Loại văn bản  | Cũ/lịch sử: Thông tư, Chỉ thị, HĐBT, LĐTBXH-TT, QĐ-UBND (422 số hiệu, ~54% hết hiệu lực) | Luật hiện đại: Bộ luật Lao động 45/2019/QH14, Nghị định mới, QH15 |
| Số hiệu ví dụ | `7/LĐTBXH-TT`, `174/HĐBT`, `276/CT`                                                      | `45/2019/QH14`, `54/2024/QH15`                                    |

**Mismatch:** chấm câu hỏi luật hiện đại trên DB cũ → văn bản nguồn không có trong DB →
`context_recall`, `context_precision`, `Hit@K` ≈ 0 và `faithfulness` thấp. Kết quả vô nghĩa
(lỗi coverage, không phải lỗi hệ thống).

## 2. Các hướng đã cân nhắc

| Hướng        | Mô tả                                                          | Đánh giá                                                                     |
| ------------ | -------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| A            | Giữ DB cũ, chỉ chấm answer-quality                             | Nhanh, nhưng metric retrieval = 0, khó giải thích                            |
| **B (chọn)** | Ingest `article_content` subset lao động vào ChromaDB rồi eval | Test set ↔ corpus nhất quán, metric công bằng, nâng cấp DB lên luật hiện đại |
| C            | Bỏ HF, dùng LLM-expert sinh QA từ DB cũ                        | Coverage 100% nhưng lệch yêu cầu + "vừa sinh đề vừa chấm"                    |

## 3. Lý do chọn thangvip làm nguồn chính

- Mỗi row = `article_content` (corpus để ingest) + `generated_qa_pairs` (question + answer + difficulty).
- Answer là văn bản tự nhiên → dùng trực tiếp làm `ground_truth` cho RAGAS.
- YuITC chỉ có `question` + `context_list` (không có answer NL, câu hỏi đúng/sai) → để pha 2.

**Lưu ý trung thực:** answer thangvip là **LLM sinh** (synthetic). Giảm thiểu bằng LLM-verify +
spot-check thủ công ~10–15 câu.

## 4. Kiến trúc pipeline

```
src/eval/dataset_builder/
  fetch_hf.py             # load 2 dataset HF -> cache data/raw/
  filter_labor.py         # lọc lao động (keyword + LLM verify tùy chọn)
  normalize.py            # đưa về schema eval_qa.json
  ingest_labor_corpus.py  # ingest article_content subset -> ChromaDB
  build_eval_set.py       # dedup, cân bằng, sample, ghi eval_qa.json
```

### Bước 1 — Fetch & cache

`load_dataset(...)` → `data/raw/*.parquet`. Cache để chạy lặp không tải lại.

### Bước 2 — Lọc lao động (keyword-first)

Lexicon: `lao động, người sử dụng lao động, hợp đồng lao động, tiền lương, nghỉ hằng năm,
làm thêm giờ, sa thải, kỷ luật lao động, trợ cấp thôi việc, bảo hiểm xã hội, bảo hiểm thất nghiệp,
công đoàn, đình công, tranh chấp lao động, thử việc, an toàn vệ sinh lao động, thai sản...`

- thangvip: match `doc_name` + `article_content`
- YuITC: match `question` + `context_list`
- Pass 2 (tùy chọn): Gemini xác nhận "thuộc luật lao động VN?" chỉ trên candidate đã match.

### Bước 3 — Normalize (tương thích ngược eval_qa.json)

```json
{
  "question": "...",
  "ground_truth": "...",
  "relevant_docs": ["45/2019/QH14"],
  "difficulty": "easy|medium|hard",
  "gold_context": "...",
  "source": "thangvip|YuITC"
}
```

Field thừa vô hại vì script eval đọc bằng `.get()`.

### Bước 4 — Ingest corpus lao động vào ChromaDB

Chunk + embed `gold_context`, set metadata `so_ky_hieu` = số hiệu văn bản.
**Then chốt:** `relevant_docs` (Bước 3) và `so_ky_hieu` (lúc ingest) phải cùng chuẩn số hiệu thì
`measure_retrieval.py` mới đo Hit@K được. Dùng collection riêng `labor_law_modern` để không trộn DB cũ.

### Bước 5 — Build eval set

Dedup theo question chuẩn hóa → cân bằng `difficulty` → sample 40–60 câu → ghi `data/eval_qa.json`
(backup `eval_qa.legacy.json`).

### Bước 6 — Chạy eval (script có sẵn)

1. `measure_retrieval.py` → Hit@K, MRR
2. `run_baseline_only.py` → cache đáp án baseline
3. `eval_ragas.py all` → faithfulness, answer_relevancy, context_precision, context_recall
4. `eval_agent.py` → so sánh Baseline vs Agentic

## 5. Rủi ro & xử lý

| Rủi ro                                     | Xử lý                                                          |
| ------------------------------------------ | -------------------------------------------------------------- |
| Rate limit free-tier Gemini                | Keyword lọc trước; ingest retry; eval đã có `RATE_LIMIT_DELAY` |
| ground_truth synthetic                     | LLM-verify + spot-check thủ công                               |
| Số hiệu lệch giữa relevant_docs ↔ metadata | Chuẩn hóa số hiệu một chỗ; test lại `measure_retrieval`        |
| Ghi đè eval_qa.json                        | Backup `eval_qa.legacy.json` trước khi ghi                     |

## 6. Phạm vi triển khai

- **Pha 1 (MVP):** chỉ thangvip + Hướng B, bỏ LLM-verify, sample ~40 câu → chạy full eval.
- **Pha 2:** thêm YuITC + LLM-verify để mở rộng & tăng độ tin cậy.

## 7. Kết quả Pha 1 (đã chạy)

**Bộ test:** 40 câu (BHXH 41/2024/QH15 + Công đoàn 50/2024/QH15), cân bằng difficulty.
**Corpus:** `vector_db_labor/labor_law` — 178 Điều / 335 vectors.

### Retrieval (`measure_retrieval.py`)
| HitRate@1 | HitRate@3 | HitRate@5 | MRR |
|---|---|---|---|
| 87.5% | 92.5% | 95.0% | 0.90 |

### RAGAS — Baseline vs Agentic
| Metric | Baseline RAG | Agentic RAG |
|---|---|---|
| faithfulness | **0.749** | 0.135 |
| answer_relevancy | 0.818 | 0.771 |
| context_precision | 0.90 | 0.85 |
| context_recall | 0.871 | 0.828 |

### Diễn giải quan trọng
- **Baseline cao hơn ở mọi metric** vì câu trả lời bám sát đúng các chunk luật retrieved.
- **Agentic faithfulness sụt mạnh (0.13)** KHÔNG hẳn do agent bịa: agent trả lời 3 khối,
  trong đó khối "Kiểm chứng thực tế" lấy nội dung từ **web/báo** — nội dung này KHÔNG nằm trong
  `retrieved_contexts` (chỉ gồm chunk luật). RAGAS faithfulness chấm câu trả lời so với
  `retrieved_contexts`, nên mọi câu lấy từ web bị tính là "không trung thực" → điểm thấp.
- **Cách sửa cho Pha 2 (eval công bằng cho agent):** đưa luôn nội dung web mà agent đã đọc
  (`scrape_web_page`) vào `retrieved_contexts`, hoặc tách riêng đánh giá khối pháp lý vs khối web.
