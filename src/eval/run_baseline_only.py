import sys
import os
import json
import time
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from src.retrieval.baseline_rag import LegalRAG


def main():
    print("Loading test questions...")
    with open("data/eval_qa.json", "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    print("Initializing LegalRAG...")
    rag = LegalRAG()

    # Resume from checkpoint if exists
    start_idx = 0
    results = []
    if os.path.exists("data/baseline_answers.csv"):
        existing_df = pd.read_csv("data/baseline_answers.csv")
        start_idx = len(existing_df)
        results = existing_df.to_dict("records")
        print(f"  🔄 Tiếp tục từ câu {start_idx + 1} (đã có {start_idx} câu)")

    for idx, item in enumerate(qa_data[start_idx:], start=start_idx):
        q = item["question"]
        print(f"[{idx+1}/{len(qa_data)}] {q[:60]}...", end=" ", flush=True)
        try:
            response = rag.query(q)
            results.append(
                {
                    "index": idx + 1,
                    "question": q,
                    "ground_truth": item.get("ground_truth", ""),
                    "relevant_docs": ";".join(item.get("relevant_docs", [])),
                    "answer": str(response),
                }
            )
            print(f"✅ ({len(str(response))} chars)", flush=True)
        except Exception as e:
            print(f"❌ {e}", flush=True)
            results.append(
                {
                    "index": idx + 1,
                    "question": q,
                    "ground_truth": item.get("ground_truth", ""),
                    "relevant_docs": ";".join(item.get("relevant_docs", [])),
                    "answer": f"ERROR: {e}",
                }
            )

        # Save progress every 5 questions
        if (idx + 1) % 5 == 0:
            pd.DataFrame(results).to_csv("data/baseline_answers.csv", index=False)
            print(f"  [Đã lưu checkpoint: {idx+1}/{len(qa_data)}]")

        # Delay to respect Gemini free tier rate limits (~15 RPM)
        time.sleep(3)

    df = pd.DataFrame(results)
    df.to_csv("data/baseline_answers.csv", index=False)
    print(f"\n✅ Đã lưu {len(results)} câu trả lời Baseline RAG vào data/baseline_answers.csv")


if __name__ == "__main__":
    main()
