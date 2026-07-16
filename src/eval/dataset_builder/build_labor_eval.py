"""Bước 2-3-5 — Lọc luật lao động, normalize về schema eval_qa.json, sample.

Chạy:
    python -m src.eval.dataset_builder.build_labor_eval            # 40 câu
    python -m src.eval.dataset_builder.build_labor_eval --n 60
    python -m src.eval.dataset_builder.build_labor_eval --no-write # chỉ in thống kê
"""

import os
import sys
import json
import random
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../")))

import pandas as pd

from src.eval.dataset_builder import config

random.seed(42)


def load_selected_rows() -> pd.DataFrame:
    if not os.path.exists(config.THANGVIP_PARQUET):
        from src.eval.dataset_builder.fetch_hf import fetch_thangvip
        fetch_thangvip()
    df = pd.read_parquet(config.THANGVIP_PARQUET)
    sub = df[df["doc_name"].isin(config.SELECTED_DOCS)].reset_index(drop=True)
    if sub.empty:
        raise SystemExit("Không tìm thấy văn bản nào khớp SELECTED_DOCS.")
    return sub


def unique_articles(sub: pd.DataFrame) -> list[dict]:
    """Trả về danh sách Điều duy nhất (cho ingest corpus)."""
    seen = set()
    arts = []
    for _, row in sub.iterrows():
        so_hieu = config.extract_so_hieu(row["doc_name"])
        art_no = config.extract_article_no(row["article_content"])
        art_id = config.make_article_id(so_hieu, art_no)
        if art_id in seen:
            continue
        seen.add(art_id)
        arts.append({
            "article_id": art_id,
            "so_hieu": so_hieu,
            "article_no": art_no,
            "doc_name": row["doc_name"],
            "article_content": row["article_content"],
        })
    return arts


def build_pool(sub: pd.DataFrame) -> list[dict]:
    """Explode QA pairs -> records schema eval_qa.json, dedup theo câu hỏi."""
    pool = []
    seen_q = set()
    for _, row in sub.iterrows():
        so_hieu = config.extract_so_hieu(row["doc_name"])
        art_no = config.extract_article_no(row["article_content"])
        art_id = config.make_article_id(so_hieu, art_no)
        for qa in row["generated_qa_pairs"]:
            q = (qa.get("question") or "").strip()
            a = (qa.get("answer") or "").strip()
            if not q or not a:
                continue
            key = config.normalize_question(q)
            if key in seen_q:
                continue
            seen_q.add(key)
            pool.append({
                "question": q,
                "ground_truth": a,
                "relevant_docs": [art_id],
                "difficulty": qa.get("difficulty", ""),
                "question_type": qa.get("question_type", ""),
                "van_ban": so_hieu,
                "gold_context": row["article_content"],
                "source": "thangvip",
            })
    return pool


def stratified_sample(pool: list[dict], n: int) -> list[dict]:
    """Sample n câu cân bằng theo difficulty."""
    by_diff = defaultdict(list)
    for item in pool:
        by_diff[item.get("difficulty") or "unknown"].append(item)

    groups = list(by_diff.keys())
    per = max(1, n // len(groups))
    chosen = []
    for g in groups:
        bucket = by_diff[g][:]
        random.shuffle(bucket)
        chosen.extend(bucket[:per])

    # Bù cho đủ n nếu thiếu/dư
    if len(chosen) < n:
        rest = [x for x in pool if x not in chosen]
        random.shuffle(rest)
        chosen.extend(rest[: n - len(chosen)])
    random.shuffle(chosen)
    return chosen[:n]


def print_stats(pool: list[dict], sample: list[dict]):
    def dist(items, key):
        d = defaultdict(int)
        for x in items:
            d[x.get(key) or "?"] += 1
        return dict(sorted(d.items()))

    print(f"\n{'='*55}")
    print("  THỐNG KÊ BỘ TEST LUẬT LAO ĐỘNG (thangvip)")
    print(f"{'='*55}")
    print(f"  Văn bản nguồn   : {config.SELECTED_DOCS}")
    print(f"  Pool (sau dedup): {len(pool)} câu")
    print(f"  Sample          : {len(sample)} câu")
    print(f"  Difficulty (pool)  : {dist(pool, 'difficulty')}")
    print(f"  Difficulty (sample): {dist(sample, 'difficulty')}")
    print(f"  Loại câu (sample)  : {dist(sample, 'question_type')}")
    print(f"  Theo văn bản (sample): {dist(sample, 'van_ban')}")


def write_eval_qa(sample: list[dict]):
    # Backup file cũ
    if os.path.exists(config.EVAL_QA_PATH) and not os.path.exists(config.EVAL_QA_LEGACY_PATH):
        os.replace(config.EVAL_QA_PATH, config.EVAL_QA_LEGACY_PATH)
        print(f"  💾 Backup file cũ -> {config.EVAL_QA_LEGACY_PATH}")
    with open(config.EVAL_QA_PATH, "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)
    print(f"  📄 Ghi {len(sample)} câu -> {config.EVAL_QA_PATH}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="số câu sample (mặc định 40)")
    ap.add_argument("--no-write", action="store_true",
                    help="chỉ in thống kê, không ghi eval_qa.json")
    args = ap.parse_args()

    sub = load_selected_rows()
    pool = build_pool(sub)
    arts = unique_articles(sub)
    sample = stratified_sample(pool, args.n)

    print_stats(pool, sample)
    print(f"  Số Điều duy nhất (corpus ingest): {len(arts)}")

    # Luôn ghi pool đầy đủ để tra cứu / mở rộng
    with open(config.EVAL_POOL_PATH, "w", encoding="utf-8") as f:
        json.dump(pool, f, ensure_ascii=False, indent=2)
    print(f"  📄 Ghi pool -> {config.EVAL_POOL_PATH}")

    if not args.no_write:
        write_eval_qa(sample)
    else:
        print("  (--no-write: bỏ qua ghi eval_qa.json)")


if __name__ == "__main__":
    main()
