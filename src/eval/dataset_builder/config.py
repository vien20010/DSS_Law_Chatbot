"""Cấu hình & helper dùng chung cho pipeline xây bộ test luật lao động."""

import re

# --- Đường dẫn ---
RAW_DIR = "data/raw"
THANGVIP_PARQUET = f"{RAW_DIR}/thangvip.parquet"

# Bộ test & corpus đầu ra (tách riêng khỏi DB cũ ./vector_db để không trộn lẫn)
EVAL_QA_PATH = "data/eval_qa.json"
EVAL_QA_LEGACY_PATH = "data/eval_qa.legacy.json"
EVAL_POOL_PATH = "data/labor_eval_pool.json"   # toàn bộ QA đã lọc (chưa sample)
LABOR_DB_PATH = "vector_db_labor"
LABOR_COLLECTION = "labor_law"

# --- Phạm vi MVP (Pha 1): chỉ 2 luật lao động/an sinh đã BAN HÀNH & hiện hành ---
# (bỏ "Dự thảo" và Luật BHXH 58/2014 đã được thay thế bởi 41/2024)
SELECTED_DOCS = [
    "Luật Bảo hiểm xã hội của Quốc hội, số 41/2024/QH15",
    "Luật Công đoàn của Quốc hội, số 50/2024/QH15",
]

# Từ khóa lao động (để mở rộng lọc ở Pha 2 / khi dùng nguồn khác)
LABOR_KEYWORDS = [
    "lao động", "người sử dụng lao động", "hợp đồng lao động", "tiền lương",
    "nghỉ hằng năm", "nghỉ hàng năm", "làm thêm giờ", "sa thải",
    "kỷ luật lao động", "trợ cấp thôi việc", "bảo hiểm xã hội",
    "bảo hiểm thất nghiệp", "công đoàn", "đình công", "tranh chấp lao động",
    "thử việc", "an toàn vệ sinh lao động", "an toàn, vệ sinh lao động", "thai sản",
]


def extract_so_hieu(doc_name: str) -> str:
    """'Luật ... số 41/2024/QH15' -> '41/2024/QH15'."""
    m = re.search(r"số\s+([\w/.\-]+/QH\d+)", doc_name)
    if m:
        return m.group(1)
    # fallback: bất kỳ mẫu số/năm/cơ quan nào
    m = re.search(r"([\w.\-]+/\d{4}/[\w.\-]+)", doc_name)
    return m.group(1) if m else doc_name.strip()


def extract_article_no(article_content: str) -> str | None:
    """'Điều 5. ...' -> '5'."""
    m = re.match(r"\s*Điều\s+(\d+)", article_content or "")
    return m.group(1) if m else None


def make_article_id(so_hieu: str, article_no: str | None) -> str:
    """Khóa gold cấp Điều, dùng cho relevant_docs & metadata so_ky_hieu.

    Cấp Điều (không phải cấp luật) để Hit@K có ý nghĩa — nếu chỉ cấp luật thì
    với 2 luật, retrieve trúng bất kỳ chunk nào cũng tính hit -> metric vô nghĩa.
    """
    if article_no:
        return f"{so_hieu} Điều {article_no}"
    return so_hieu


def is_labor_related(text: str) -> bool:
    low = (text or "").lower()
    return any(kw in low for kw in LABOR_KEYWORDS)


def normalize_question(q: str) -> str:
    """Chuẩn hóa để dedup."""
    return re.sub(r"\s+", " ", (q or "").strip().lower())
