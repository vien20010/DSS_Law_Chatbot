import os
import sys
import json
import asyncio
import pandas as pd
from dotenv import load_dotenv

from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
from llama_index.llms.google_genai import GoogleGenAI

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from src.retrieval.baseline_rag import LegalRAG

load_dotenv()


async def run_evaluation():
    print("Loading test cases from data/eval_qa.json...")
    with open("data/eval_qa.json", "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    print("Initializing Baseline LegalRAG...")
    rag = LegalRAG()

    llm = GoogleGenAI(model="gemini-3.1-flash-lite")
    faithfulness_evaluator = FaithfulnessEvaluator(llm=llm)
    relevancy_evaluator = RelevancyEvaluator(llm=llm)

    results_list = []
    print("Running LlamaIndex Evaluation (this may take a minute)...\n")
    for idx, item in enumerate(qa_data):
        q = item["question"]
        print(f"[{idx+1}/{len(qa_data)}] Evaluating Q: {q}")

        response = rag.query(q)

        faith_eval = await faithfulness_evaluator.aevaluate_response(
            response=response
        )
        rel_eval = await relevancy_evaluator.aevaluate_response(
            query=q, response=response
        )

        results_list.append(
            {
                "Question": q,
                "Answer": str(response),
                "Faithfulness_Pass": faith_eval.passing,
                "Faithfulness_Score": faith_eval.score,
                "Relevancy_Pass": rel_eval.passing,
                "Relevancy_Score": rel_eval.score,
            }
        )
        print(
            f"  -> Faithfulness: {'PASS' if faith_eval.passing else 'FAIL'} "
            f"(Score: {faith_eval.score})"
        )
        print(
            f"  -> Relevancy: {'PASS' if rel_eval.passing else 'FAIL'} "
            f"(Score: {rel_eval.score})"
        )

    print("\n=== EVALUATION SUMMARY ===")
    df = pd.DataFrame(results_list)
    faith_pass = df["Faithfulness_Pass"].sum()
    relev_pass = df["Relevancy_Pass"].sum()
    n = len(df)
    print(f"  Faithfulness Pass: {faith_pass}/{n} ({faith_pass/n:.1%})")
    print(f"  Faithfulness Score TB: {df['Faithfulness_Score'].mean():.3f}")
    print(f"  Relevancy Pass: {relev_pass}/{n} ({relev_pass/n:.1%})")
    print(f"  Relevancy Score TB: {df['Relevancy_Score'].mean():.3f}")

    df.to_csv("data/eval_results.csv", index=False)
    print("\nDetailed results saved to data/eval_results.csv")


if __name__ == "__main__":
    asyncio.run(run_evaluation())
