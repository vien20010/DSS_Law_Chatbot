import os
import sys
import json
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))


def load_eval_results(path="data/eval_results.csv") -> pd.DataFrame | None:
    if not os.path.exists(path):
        print(f"⚠️  Không tìm thấy {path}. Chạy eval_agent.py trước.")
        return None
    return pd.read_csv(path)


def load_test_questions(path="data/eval_qa.json") -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_report(
    df: pd.DataFrame | None = None,
    qa_data: list[dict] | None = None,
):
    if df is None:
        df = load_eval_results()
    if df is None:
        return

    if qa_data is None:
        qa_data = load_test_questions()

    print("=" * 70)
    print("  📋 BÁO CÁO ĐÁNH GIÁ & PHÁT HIỆN ẢO GIÁC (HALLUCINATION)")
    print("  Dành cho T2 (Đạt) — Prompt Tuning")
    print("=" * 70)

    for pipeline in df["Pipeline"].unique():
        subset = df[df["Pipeline"] == pipeline].copy()
        if subset.empty:
            continue

        print(f"\n{'─'*70}")
        print(f"  🔷 PIPELINE: {pipeline}")
        print(f"{'─'*70}")

        n = len(subset)
        faith_pass = subset["Faithfulness_Pass"].sum()
        relev_pass = subset["Relevancy_Pass"].sum()
        print(f"  Tổng số: {n}")
        print(f"  ✅ Faithfulness Pass: {faith_pass}/{n} ({faith_pass/n:.1%})")
        print(f"  ✅ Relevancy Pass:   {relev_pass}/{n} ({relev_pass/n:.1%})")

        # === Hallucination candidates (FAIL Faithfulness) ===
        hallucinated = subset[~subset["Faithfulness_Pass"]]
        if not hallucinated.empty:
            print(f"\n  ⛔ DANH SÁCH ẢO GIÁC (Faithfulness FAIL) — cần gửi T2:")
            print(f"  {'#'*5} Tổng cộng {len(hallucinated)} câu bị ảo giác\n")
            for _, row in hallucinated.iterrows():
                idx = int(row.get("index", subset.index.get_loc(row.name) + 1))
                qa_item = qa_data[idx - 1] if qa_data and idx <= len(qa_data) else {}
                gt = qa_item.get("ground_truth", "N/A")[:120]
                answer = str(row.get("Answer", ""))[:200]

                print(f"  ┌─ [#{idx}] Câu hỏi:")
                print(f"  │ {row['Question']}")
                print(f"  ├─ Ground Truth:")
                print(f"  │ {gt}")
                print(f"  ├─ Model Answer ({pipeline}):")
                print(f"  │ {answer}")
                print(f"  ├─ Faithfulness Score: {row['Faithfulness_Score']:.2f}")
                print(f"  └─ Relevancy Score:   {row['Relevancy_Score']:.2f}")
                print()

        # === Low Relevancy (trả lời không đúng trọng tâm) ===
        irrelevant = subset[~subset["Relevancy_Pass"]]
        if not irrelevant.empty:
            print(f"\n  ⚠️ DANH SÁCH TRẢ LỜI LẠC ĐỀ (Relevancy FAIL):")
            for _, row in irrelevant.iterrows():
                idx = int(row.get("index", subset.index.get_loc(row.name) + 1))
                print(f"  [{idx}] {row['Question'][:65]} (Score: {row['Relevancy_Score']:.2f})")

        # === Summary stats ===
        print(f"\n  📊 Thống kê:")
        print(f"    Faithfulness Score TB: {subset['Faithfulness_Score'].mean():.3f}")
        print(f"    Relevancy Score TB:    {subset['Relevancy_Score'].mean():.3f}")
        print(f"    Tỷ lệ ảo giác:         {(1 - faith_pass/n)*100:.1f}%")

    # === Comparison between pipelines ===
    if len(df["Pipeline"].unique()) > 1:
        print(f"\n{'='*70}")
        print("  📊 SO SÁNH GIỮA CÁC PIPELINE")
        print(f"{'='*70}")
        comp = df.groupby("Pipeline").agg(
            faith_score=("Faithfulness_Score", "mean"),
            faith_rate=("Faithfulness_Pass", "mean"),
            relev_score=("Relevancy_Score", "mean"),
            relev_rate=("Relevancy_Pass", "mean"),
        )
        comp["faith_rate"] = comp["faith_rate"] * 100
        comp["relev_rate"] = comp["relev_rate"] * 100
        print(comp.to_string())
        print()

    # === Export hallucination list for T2 ===
    hallucination_list = []
    for pipeline in df["Pipeline"].unique():
        subset = df[df["Pipeline"] == pipeline]
        hallucinated = subset[~subset["Faithfulness_Pass"]]
        for _, row in hallucinated.iterrows():
            idx = int(row.get("index", 0))
            qa_item = qa_data[idx - 1] if qa_data and 0 < idx <= len(qa_data) else {}
            hallucination_list.append(
                {
                    "pipeline": pipeline,
                    "question": row["Question"],
                    "model_answer": row["Answer"][:500],
                    "ground_truth": qa_item.get("ground_truth", ""),
                    "faithfulness_score": row["Faithfulness_Score"],
                    "relevancy_score": row["Relevancy_Score"],
                }
            )

    out_path = "data/hallucination_report.csv"
    if hallucination_list:
        pd.DataFrame(hallucination_list).to_csv(out_path, index=False)
        print(f"📄 Báo cáo hallucination chi tiết: {out_path}")
        print(f"   → Gửi file này cho T2 (Đạt) để tuning prompt!")
    else:
        print("✅ Không phát hiện hallucination nào!")
        # Still save empty report
        pd.DataFrame(columns=[
            "pipeline", "question", "model_answer", "ground_truth",
            "faithfulness_score", "relevancy_score"
        ]).to_csv(out_path, index=False)

    print(f"\n💡 Hướng dẫn:")
    print(f"   1. Gửi file '{out_path}' cho T2")
    print(f"   2. T2 cần xem từng câu, phân tích lý do ảo giác")
    print(f"   3. Điều chỉnh System Prompt trong legal_agent.py")
    print(f"   4. Chạy lại eval_agent.py để kiểm tra cải thiện")


if __name__ == "__main__":
    generate_report()
