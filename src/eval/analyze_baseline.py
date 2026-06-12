import pandas as pd
import json


def analyze_answers(csv_path="data/baseline_answers.csv", qa_path="data/eval_qa.json"):
    df = pd.read_csv(csv_path)
    with open(qa_path) as f:
        qa = json.load(f)

    print("=" * 65)
    print("  PHÂN TÍCH CHẤT LƯỢNG BASELINE RAG")
    print("  (40 câu trả lời từ mock data)")
    print("=" * 65)

    n = len(df)
    error_count = len(df[df["answer"].str.startswith("ERROR", na=False)])
    avg_len = df["answer"].str.len().mean()

    print(f"\n📊 Tổng quan:")
    print(f"  Câu trả lời: {n}")
    print(f"  Lỗi:          {error_count}")
    print(f"  Độ dài TB:    {avg_len:.0f} chars")

    # Detect potential hallucination patterns
    print(f"\n🔍 Phân tích ảo giác tiềm năng:")
    hallucination_candidates = []
    for _, row in df.iterrows():
        if row["answer"].startswith("ERROR"):
            continue
        idx = int(row["index"]) - 1
        gt = qa[idx]["ground_truth"] if 0 <= idx < len(qa) else ""

        answer_lower = row["answer"].lower()
        gt_lower = gt.lower()

        # Check 1: Answer too short (may be incomplete)
        if len(str(row["answer"])) < 50:
            hallucination_candidates.append(
                (row["index"], "Câu trả lời quá ngắn", row["question"][:60])
            )
            continue

        # Check 2: Missing key numbers from ground truth
        import re
        gt_numbers = re.findall(r"\d+", gt)
        ans_numbers = re.findall(r"\d+", str(row["answer"]))
        key_numbers = [n for n in gt_numbers if len(n) > 1]
        if key_numbers:
            missing = [n for n in key_numbers if n not in ans_numbers]
            if missing:
                hallucination_candidates.append(
                    (row["index"],
                     f"Thiếu số liệu: {missing}", row["question"][:60])
                )

    if hallucination_candidates:
        for idx, reason, q in hallucination_candidates:
            print(f"  ⚠️  [#{idx}] {reason}")
            print(f"       {q}...")
    else:
        print("  ✅ Không phát hiện ảo giác rõ ràng!")

    # Sample analysis
    print(f"\n📝 Mẫu câu trả lời:")
    for i in [0, 5, 11, 19, 35]:
        if i < len(df):
            row = df.iloc[i]
            print(f"\n  [#{row['index']}] {row['question'][:60]}...")
            print(f"  → {str(row['answer'])[:120]}...")

    # Save analysis
    df_hall = pd.DataFrame(
        hallucination_candidates, columns=["index", "reason", "question"]
    )
    df_hall.to_csv("data/hallucination_analysis.csv", index=False)
    print(f"\n📄 Phân tích chi tiết lưu: data/hallucination_analysis.csv")


if __name__ == "__main__":
    analyze_answers()
