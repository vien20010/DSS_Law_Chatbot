import os
import sys
import json
import pandas as pd
from collections import defaultdict

sys.path.append(os.path.abspath("."))
from src.retrieval.baseline_rag import LegalRAG

TOP_K_VALUES = [1, 3, 5, 10]


def load_test_questions(path="data/eval_qa.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_retrieval_metrics(rag: LegalRAG, test_questions: list[dict]) -> dict:
    retriever = rag.index.as_retriever(similarity_top_k=max(TOP_K_VALUES))

    per_query_log = []
    total_recall = {k: 0 for k in TOP_K_VALUES}
    reciprocal_ranks = []

    for idx, item in enumerate(test_questions):
        q = item["question"]
        gt_ids = set(item.get("relevant_docs", []))

        retrieved_nodes = retriever.retrieve(q)

        rank_so_ky_hieu = [
            n.node.metadata.get("so_ky_hieu", "") for n in retrieved_nodes
        ]

        found_rank = None
        for rank, so_ky_hieu in enumerate(rank_so_ky_hieu, start=1):
            if so_ky_hieu in gt_ids:
                found_rank = rank
                break

        if found_rank:
            reciprocal_ranks.append(1.0 / found_rank)
            for k in TOP_K_VALUES:
                if found_rank <= k:
                    total_recall[k] += 1
        else:
            reciprocal_ranks.append(0.0)

        top_k_results = {}
        for k in TOP_K_VALUES:
            hit_ids = rank_so_ky_hieu[:k]
            top_k_results[f"Hit@{k}"] = int(any(hid in gt_ids for hid in hit_ids))

        per_query_log.append(
            {
                "index": idx + 1,
                "question": q,
                "relevant_docs": list(gt_ids),
                "retrieved_at_rank": rank_so_ky_hieu[:10],
                "found_at_rank": found_rank,
                **top_k_results,
            }
        )

    n = len(test_questions)
    hit_rate = {f"HitRate@{k}": total_recall[k] / n for k in TOP_K_VALUES}
    mrr = sum(reciprocal_ranks) / n if reciprocal_ranks else 0.0

    return {
        "hit_rate": hit_rate,
        "mrr": mrr,
        "per_query_log": per_query_log,
    }


def print_report(metrics: dict):
    print("=" * 60)
    print("  RETRIEVAL EVALUATION REPORT")
    print("=" * 60)

    print(f"\n📊 Hit Rate (tỷ lệ tìm đúng văn bản trong Top-K):")
    for k, v in metrics["hit_rate"].items():
        bar = "█" * int(v * 30) + "░" * (30 - int(v * 30))
        print(f"  {k:>12}: {v:.1%}  {bar}")

    print(f"\n🎯 MRR (Mean Reciprocal Rank): {metrics['mrr']:.4f}")
    print()

    n = len(metrics["per_query_log"])
    fail_count = sum(
        1 for q in metrics["per_query_log"] if q["found_at_rank"] is None
    )
    print(f"📋 Tổng số câu hỏi: {n}")
    print(f"❌  Số câu FAIL (không tìm thấy): {fail_count} ({fail_count/n:.1%})")
    print(f"✅ Số câu PASS (tìm thấy ít nhất 1 docs): {n - fail_count} ({(n-fail_count)/n:.1%})")

    if fail_count > 0:
        print(f"\n⚠️  DANH SÁCH CÂU FAIL (cần báo T1):")
        for q in metrics["per_query_log"]:
            if q["found_at_rank"] is None:
                print(f"  [{q['index']}] {q['question'][:80]}")
                print(f"      Cần tìm: {q['relevant_docs']}")
                print(f"      Tìm được: {q['retrieved_at_rank'][:5]}")
                print()


def save_detailed_results(metrics: dict, path="data/retrieval_metrics.csv"):
    rows = []
    for q in metrics["per_query_log"]:
        rows.append(
            {
                "index": q["index"],
                "question": q["question"],
                "relevant_docs": ";".join(q["relevant_docs"]),
                "retrieved_rank_1_10": ";".join(q["retrieved_at_rank"]),
                "found_at_rank": q["found_at_rank"] if q["found_at_rank"] else "NOT_FOUND",
                "Hit@1": q["Hit@1"],
                "Hit@3": q["Hit@3"],
                "Hit@5": q["Hit@5"],
                "Hit@10": q["Hit@10"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"📄 Chi tiết đã lưu tại: {path}")


if __name__ == "__main__":
    print("Loading LegalRAG...")
    rag = LegalRAG()

    print("Loading test questions...")
    test_questions = load_test_questions()

    print(f"Evaluating retrieval on {len(test_questions)} questions...\n")
    metrics = compute_retrieval_metrics(rag, test_questions)

    print_report(metrics)
    save_detailed_results(metrics)
