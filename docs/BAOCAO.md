# Báo cáo: Xây bộ test ground-truth & Đánh giá RAG bằng RAGAS

**Dự án:** DSS Law Chatbot — Agentic RAG cho Luật Lao động Việt Nam
**Phạm vi báo cáo:** từ dựng dữ liệu đánh giá → đo lường → so sánh Baseline vs Agentic

---

## 1. Bài toán

Trước đây hệ thống đánh giá bằng `FaithfulnessEvaluator` + `RelevancyEvaluator` (LlamaIndex) —
loại đánh giá **không cần đáp án mẫu**:

- **Faithfulness:** câu trả lời (A) có nằm trong đoạn luật lấy được từ DB (B) không, hay tự bịa?
  → đo **ảo giác / độ bám database**.
- **Relevancy:** câu trả lời (A) có giải quyết đúng câu hỏi (C) không, hay lạc đề?
  → đo **độ đúng trọng tâm**.

Để nâng cấp lên **RAGAS**, cần thêm `ground_truth` (đáp án mẫu) cho mỗi câu hỏi. Vì vậy
`eval_qa.json` được bổ sung trường `ground_truth`.

> **Hai cách lấy ground_truth** (ưu tiên cách 1): (1) lọc từ dataset có sẵn — đáng tin vì
> không tự bịa; (2) dùng một LLM khác đóng vai chuyên gia sinh đáp án. Báo cáo này dùng **cách 1**.

---

## 2. Dựng dữ liệu (build `eval_qa.json`)

- **Nguồn:** dataset `thangvip/vietnamese-legal-qa` (HuggingFace) — mỗi văn bản luật đã có sẵn
  cặp `question + answer` và nội dung điều luật.
- **Lọc luật lao động:** từ 141 văn bản luật tổng quát → giữ **2 luật hiện hành**:
  Luật BHXH số 41/2024/QH15 và Luật Công đoàn số 50/2024/QH15
  (bỏ "Dự thảo" và Luật BHXH 2014 đã được thay thế).
- **Kết quả:** **40 câu test**, cân bằng độ khó (13 easy / 14 medium / 13 hard), mỗi câu gồm:
  `question`, `ground_truth`, `relevant_docs` (cấp Điều), `gold_context`.

### Vấn đề coverage đã xử lý

DB cũ toàn văn bản lịch sử (HĐBT, LĐTBXH-TT...), còn câu hỏi mới là luật hiện đại → nếu chấm
chéo thì retrieval ≈ 0 (lỗi thiếu dữ liệu, **không phải lỗi hệ thống**). Giải pháp: **ingest luôn
các điều luật nguồn vào ChromaDB riêng** (`vector_db_labor`, 178 Điều / 335 vectors) để bộ test
và corpus nhất quán → đo lường công bằng.

---

## 3. Baseline vs Agentic — đang so sánh cái gì?

Hai **phiên bản** của hệ thống (làm đơn giản trước, nâng cấp sau):

| | Baseline RAG (Pipeline 1) | Agentic RAG (Pipeline 2) |
|---|---|---|
| Bản chất | RAG thuần, 1 nguồn, 1 bước | Agent, đa nguồn, nhiều bước suy luận |
| Cách chạy | Câu hỏi → tra ChromaDB → LLM trả lời | `ReActAgent` tự quyết: tra luật → search báo Tuổi Trẻ → đọc bài → trả lời 3 khối |
| Công cụ | 1: vector search DB luật | 3: DB luật + web search + web scraper |
| Ưu | Nhanh, bám sát luật, trung thực cao | Có kiểm chứng thực tế + lời khuyên hành động |
| Nhược | Không có ví dụ thực tế ngoài DB | Chậm hơn, dễ lệch khỏi context luật thuần |

**Ví dụ "Nghỉ thai sản bao lâu?":**
- Baseline → trích điều luật: "Theo Điều X, lao động nữ nghỉ 6 tháng."
- Agentic → điều luật **+** bài báo Tuổi Trẻ về tranh chấp thai sản thực tế, trình bày 3 khối:
  *Cơ sở pháp lý / Khuyến nghị / Kiểm chứng thực tế (có link)*.

---

## 4. Đo lường & kết quả

### 4.1. Retrieval — tìm đúng điều luật không?

![Retrieval Hit Rate](figures/retrieval_hitrate.png)

| Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|
| 87.5% | 92.5% | 95.0% | 0.90 |

→ Tầng truy hồi **tốt**: phần lớn câu hỏi tìm đúng điều luật ngay ở vị trí số 1.

### 4.2. RAGAS — chất lượng câu trả lời

Mỗi chỉ số trong khoảng [0, 1], càng cao càng tốt.

| Chỉ số | Hỏi điều gì? |
|---|---|
| faithfulness | Trả lời có bám context lấy được không (không bịa)? |
| answer_relevancy | Trả lời có đúng trọng tâm câu hỏi không? |
| context_precision | Context lấy về có sạch/đúng không? |
| context_recall | Context có đủ thông tin để dựng đáp án chuẩn không? |

![RAGAS Baseline vs Agentic](figures/ragas_compare.png)

| Chỉ số | Baseline RAG | Agentic RAG |
|---|---|---|
| faithfulness | **0.75** | 0.13 * |
| answer_relevancy | 0.82 | 0.77 |
| context_precision | 0.90 | 0.85 |
| context_recall | 0.87 | 0.83 |

\* **Diễn giải quan trọng:** Agentic faithfulness thấp **không phải do agent bịa**. Khối "Kiểm
chứng thực tế" của agent lấy nội dung từ **web/báo** — nội dung này không nằm trong
`retrieved_contexts` (chỉ gồm chunk luật), nên RAGAS tính là "không trung thực". 3 chỉ số còn lại
của 2 pipeline xấp xỉ nhau vì không bị ảnh hưởng bởi nội dung web.

---

## 5. Kết luận & hướng tiếp theo

- **Retrieval tốt** (Hit@1 87.5%, MRR 0.90) → chiến lược ingest article nguồn vào DB hiệu quả,
  metric có ý nghĩa thật.
- **Baseline** trả lời trung thực, đúng trọng tâm trên đúng văn bản luật.
- **Agentic faithfulness thấp là do cách đo**, không kết luận agent kém hơn — cần sửa cách lấy
  context cho agent trước khi so sánh công bằng.
- **Pha 2:** (1) đưa nội dung agent scrape từ web vào `retrieved_contexts`; (2) thêm nguồn
  dataset YuITC + bước LLM-verify để mở rộng & tăng độ tin cậy bộ test.

---

## Phụ lục — cách tái tạo

```bash
export LEGAL_RAG_DB_PATH=vector_db_labor
export LEGAL_RAG_COLLECTION=labor_law

# 1. Dựng bộ test + ingest corpus
python -m src.eval.dataset_builder.build_labor_eval --n 40
python -m src.eval.dataset_builder.ingest_labor_corpus

# 2. Đo lường
python src/eval/measure_retrieval.py
python src/eval/run_baseline_only.py
python src/eval/eval_ragas.py gather-baseline
python src/eval/eval_ragas.py gather-agent
python src/eval/eval_ragas.py eval

# 3. Trực quan hóa
python notebooks/make_report_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/results_analysis.ipynb
```

**Tài liệu liên quan:** [eval_pipeline_plan.md](eval_pipeline_plan.md) ·
[notebooks/results_analysis.ipynb](../notebooks/results_analysis.ipynb)
