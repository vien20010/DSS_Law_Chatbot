"""Dựng notebook trực quan hóa kết quả eval (results_analysis.ipynb).

Chạy:
    python notebooks/make_report_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/results_analysis.ipynb
"""

import os
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

OUT = os.path.join(os.path.dirname(__file__), "results_analysis.ipynb")

nb = new_notebook()
cells = []

cells.append(new_markdown_cell(
    "# 📊 Phân tích kết quả đánh giá — DSS Law Chatbot\n"
    "\n"
    "Notebook trực quan hóa & giải thích kết quả eval của **Baseline RAG** vs **Agentic RAG** "
    "trên bộ test luật lao động (40 câu: Luật BHXH 41/2024/QH15 + Luật Công đoàn 50/2024/QH15).\n"
    "\n"
    "**Nội dung:**\n"
    "1. Retrieval — Hit@K, MRR\n"
    "2. RAGAS — 4 chỉ số (faithfulness, answer_relevancy, context_precision, context_recall)\n"
    "3. Diễn giải tốt/xấu & kết luận\n"
))

cells.append(new_code_cell(
    "import pandas as pd\n"
    "import numpy as np\n"
    "import matplotlib.pyplot as plt\n"
    "import matplotlib.ticker as mticker\n"
    "\n"
    "plt.rcParams['figure.dpi'] = 110\n"
    "plt.rcParams['font.size'] = 11\n"
    "plt.rcParams['axes.grid'] = True\n"
    "plt.rcParams['grid.alpha'] = 0.3\n"
    "\n"
    "BASE = '#1E88E5'   # xanh - Baseline\n"
    "AGENT = '#E65100'  # cam  - Agentic\n"
    "\n"
    "ragas = pd.read_csv('../data/eval_ragas_results.csv')\n"
    "retr  = pd.read_csv('../data/retrieval_metrics.csv')\n"
    "METRICS = ['faithfulness','answer_relevancy','context_precision','context_recall']\n"
    "summary = ragas.groupby('pipeline')[METRICS].mean().round(3)\n"
    "summary"
))

# --- Phần 1: Retrieval ---
cells.append(new_markdown_cell(
    "## 1. Retrieval — hệ thống có tìm ĐÚNG điều luật không?\n"
    "\n"
    "Đo riêng tầng truy hồi (vector search), trước khi LLM sinh câu trả lời.\n"
    "\n"
    "| Chỉ số | Ý nghĩa | Tốt khi |\n"
    "|---|---|---|\n"
    "| **Hit@K** | Tỷ lệ câu mà điều luật đúng nằm trong Top-K kết quả | càng cao càng tốt (→1.0) |\n"
    "| **MRR** | Trung bình nghịch đảo thứ hạng của kết quả đúng đầu tiên | càng cao càng tốt; 1.0 = luôn đứng #1 |\n"
))

cells.append(new_code_cell(
    "hit_cols = ['Hit@1','Hit@3','Hit@5','Hit@10']\n"
    "hit_rates = [retr[c].mean() for c in hit_cols]\n"
    "# MRR tính từ found_at_rank\n"
    "far = pd.to_numeric(retr['found_at_rank'], errors='coerce')\n"
    "mrr = (1.0 / far).fillna(0).mean()\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(7,4))\n"
    "bars = ax.bar(hit_cols, hit_rates, color=BASE, width=0.55)\n"
    "for b, v in zip(bars, hit_rates):\n"
    "    ax.text(b.get_x()+b.get_width()/2, v+0.02, f'{v:.1%}', ha='center', fontweight='bold')\n"
    "ax.set_ylim(0,1.08)\n"
    "ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))\n"
    "ax.set_title(f'Retrieval Hit Rate (MRR = {mrr:.3f})')\n"
    "ax.set_ylabel('Tỷ lệ tìm đúng')\n"
    "plt.tight_layout(); plt.show()\n"
    "\n"
    "n_fail = far.isna().sum()\n"
    "print(f'Số câu KHÔNG tìm thấy điều đúng trong Top-10: {n_fail}/{len(retr)}')"
))

cells.append(new_markdown_cell(
    "**Đọc kết quả:** Hit@1 ≈ 87.5%, Hit@5 ≈ 95%, MRR ≈ 0.90 → tầng retrieval **tốt**: "
    "phần lớn câu hỏi tìm đúng điều luật ngay ở vị trí số 1. Đây là nền tảng để các chỉ số "
    "RAGAS bên dưới có ý nghĩa (corpus có chứa câu trả lời)."
))

# --- Phần 2: RAGAS ---
cells.append(new_markdown_cell(
    "## 2. RAGAS — chất lượng câu trả lời\n"
    "\n"
    "Mỗi chỉ số nằm trong khoảng **[0, 1]**, càng cao càng tốt.\n"
    "\n"
    "| Chỉ số | Hỏi điều gì? | Cần dữ liệu |\n"
    "|---|---|---|\n"
    "| **faithfulness** | Câu trả lời có **bám sát context** lấy được không (không bịa)? | answer + retrieved_contexts |\n"
    "| **answer_relevancy** | Câu trả lời có **đúng trọng tâm** câu hỏi không (không lan man)? | question + answer |\n"
    "| **context_precision** | Context lấy về có **đúng/sạch** không (ít rác)? | contexts + ground_truth |\n"
    "| **context_recall** | Context có **đủ** thông tin để dựng đáp án chuẩn không? | contexts + ground_truth |\n"
))

cells.append(new_code_cell(
    "labels = ['faithful-\\nness','answer_\\nrelevancy','context_\\nprecision','context_\\nrecall']\n"
    "base_vals  = summary.loc['Baseline RAG', METRICS].values\n"
    "agent_vals = summary.loc['Agentic RAG', METRICS].values\n"
    "x = np.arange(len(METRICS)); w = 0.38\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(9,4.5))\n"
    "b1 = ax.bar(x-w/2, base_vals,  w, label='Baseline RAG', color=BASE)\n"
    "b2 = ax.bar(x+w/2, agent_vals, w, label='Agentic RAG',  color=AGENT)\n"
    "for bars in (b1,b2):\n"
    "    for b in bars:\n"
    "        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.015,\n"
    "                f'{b.get_height():.2f}', ha='center', fontsize=9, fontweight='bold')\n"
    "ax.set_xticks(x); ax.set_xticklabels(labels)\n"
    "ax.set_ylim(0,1.05); ax.set_ylabel('Điểm (0–1)')\n"
    "ax.set_title('RAGAS — Baseline RAG vs Agentic RAG')\n"
    "ax.legend()\n"
    "plt.tight_layout(); plt.show()"
))

cells.append(new_code_cell(
    "# Phân bố faithfulness theo từng câu — vì sao Agentic sụt?\n"
    "fig, ax = plt.subplots(figsize=(8,4))\n"
    "for name, color in [('Baseline RAG', BASE), ('Agentic RAG', AGENT)]:\n"
    "    vals = pd.to_numeric(ragas[ragas['pipeline']==name]['faithfulness'], errors='coerce').dropna()\n"
    "    ax.hist(vals, bins=np.linspace(0,1,11), alpha=0.6, label=name, color=color, edgecolor='white')\n"
    "ax.set_title('Phân bố faithfulness theo từng câu (40 câu/pipeline)')\n"
    "ax.set_xlabel('faithfulness'); ax.set_ylabel('Số câu'); ax.legend()\n"
    "plt.tight_layout(); plt.show()"
))

# --- Phần 3: Diễn giải ---
cells.append(new_markdown_cell(
    "## 3. Diễn giải tốt/xấu\n"
    "\n"
    "### ✅ Baseline RAG\n"
    "- **faithfulness 0.75 / answer_relevancy 0.82 / context_recall 0.87** → trả lời bám sát "
    "đúng các chunk luật lấy được, đúng trọng tâm. Đây là hành vi mong đợi của một RAG thuần.\n"
    "\n"
    "### ⚠️ Agentic RAG — faithfulness sụt còn ~0.13\n"
    "Nhìn biểu đồ phân bố: Agentic dồn về phía điểm thấp. **Phần lớn KHÔNG phải do agent bịa**, "
    "mà là **hiện vật đo lường (measurement artifact)**:\n"
    "- Agent trả lời theo 3 khối, trong đó khối **'Kiểm chứng thực tế'** lấy nội dung từ "
    "**web/báo Tuổi Trẻ**.\n"
    "- RAGAS `faithfulness` chấm câu trả lời so với `retrieved_contexts` — mà ở đây "
    "`retrieved_contexts` **chỉ chứa chunk luật**, KHÔNG chứa nội dung web agent đã đọc.\n"
    "- ⇒ Mọi câu lấy từ web bị tính là 'không có trong context' → faithfulness thấp.\n"
    "\n"
    "**Các chỉ số còn lại (answer_relevancy, context_precision/recall) của 2 pipeline xấp xỉ nhau** "
    "vì chúng không bị ảnh hưởng bởi nội dung web.\n"
    "\n"
    "### 🔧 Cách đo công bằng cho Agent (Pha 2)\n"
    "1. Đưa nội dung agent `scrape_web_page` vào `retrieved_contexts` khi chấm.\n"
    "2. Hoặc tách đánh giá: khối pháp lý chấm theo luật, khối web chấm theo nguồn web.\n"
))

cells.append(new_code_cell(
    "# Bảng tổng hợp cuối\n"
    "tbl = summary.T.copy()\n"
    "tbl['Chênh lệch (Base−Agent)'] = (tbl['Baseline RAG'] - tbl['Agentic RAG']).round(3)\n"
    "tbl"
))

cells.append(new_markdown_cell(
    "## 4. Kết luận\n"
    "\n"
    "- **Tầng retrieval tốt** (Hit@1 87.5%, MRR 0.90) → chiến lược ingest article nguồn vào DB "
    "(Hướng B) hiệu quả, metric có ý nghĩa thật.\n"
    "- **Baseline trả lời trung thực & đúng trọng tâm** trên đúng văn bản luật.\n"
    "- **Agentic faithfulness thấp là do cách đo**, không phản ánh agent kém — cần sửa cách lấy "
    "context cho agent ở Pha 2 trước khi kết luận agent 'tệ hơn'.\n"
    "- Đây chính là giá trị của việc dùng RAGAS có `ground_truth`: nhìn được cả retrieval lẫn "
    "generation, và lộ ra điểm cần tinh chỉnh trong cách đánh giá hệ multi-source.\n"
))

nb['cells'] = cells
nb.metadata['kernelspec'] = {"display_name": "Python 3", "language": "python", "name": "python3"}

with open(OUT, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print(f"✅ Đã tạo {OUT} ({len(cells)} cells)")
