import os
import sys
import json
import time
import asyncio
import warnings

# Gracefully handle nest_asyncio (uvloop in Streamlit can't be patched)
try:
    import nest_asyncio
    nest_asyncio.apply()
except (ValueError, RuntimeError, ImportError):
    warnings.warn("nest_asyncio not applied", stacklevel=2)

import pandas as pd
from dotenv import load_dotenv

from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
from llama_index.llms.google_genai import GoogleGenAI

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from src.agent.legal_agent import LegalAgent
from src.retrieval.baseline_rag import LegalRAG
from llama_index.core.base.response.schema import Response as LlamaIndexResponse

load_dotenv()

RATE_LIMIT_DELAY = 5  # seconds between agent calls to respect Gemini free tier
MAX_RETRIES = 3


async def call_with_retry(fn, *args, retries=MAX_RETRIES, delay=RATE_LIMIT_DELAY, **kwargs):
    for attempt in range(retries):
        try:
            return await fn(*args, **kwargs)
        except Exception as e:
            err_str = str(e).lower()
            is_rate_limit = "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str
            if is_rate_limit and attempt < retries - 1:
                wait = delay * (attempt + 1) * 2
                print(f"\n  ⏳ Rate limited, đợi {wait}s...", end=" ")
                await asyncio.sleep(wait)
                continue
            raise


async def evaluate_pipeline(
    name: str,
    qa_data: list[dict],
    answer_fn,
    llm,
    max_items: int | None = None,
    use_delay: bool = False,
):
    print(f"\n{'='*60}")
    print(f"  ĐÁNH GIÁ PIPELINE: {name}")
    print(f"{'='*60}")

    faithfulness_evaluator = FaithfulnessEvaluator(llm=llm)
    relevancy_evaluator = RelevancyEvaluator(llm=llm)

    results = []
    items = qa_data[:max_items] if max_items else qa_data

    for idx, item in enumerate(items):
        q = item["question"]
        print(f"[{idx+1}/{len(items)}] {q[:55]}...", end=" ")

        try:
            if use_delay:
                response = await call_with_retry(answer_fn, q)
            else:
                response = await answer_fn(q)

            faith_eval = await call_with_retry(
                faithfulness_evaluator.aevaluate_response, response=response
            )
            rel_eval = await call_with_retry(
                relevancy_evaluator.aevaluate_response, query=q, response=response
            )

            results.append(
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
                f"→ Faith: {'PASS' if faith_eval.passing else 'FAIL'} "
                f"({faith_eval.score:.2f}) | "
                f"Relev: {'PASS' if rel_eval.passing else 'FAIL'} "
                f"({rel_eval.score:.2f})"
            )
        except Exception as e:
            print(f"→ ERROR: {str(e)[:80]}")
            results.append(
                {
                    "Question": q,
                    "Answer": f"ERROR: {e}",
                    "Faithfulness_Pass": False,
                    "Faithfulness_Score": 0.0,
                    "Relevancy_Pass": False,
                    "Relevancy_Score": 0.0,
                }
            )

        if use_delay and idx < len(items) - 1:
            await asyncio.sleep(RATE_LIMIT_DELAY)

    return pd.DataFrame(results)


async def run_agent_answer(agent: LegalAgent, q: str):
    result = agent.chat(q)
    response_text = getattr(result, "response", str(result))
    return LlamaIndexResponse(response=response_text, source_nodes=[])


def print_summary(name: str, df: pd.DataFrame):
    print(f"\n{'='*60}")
    print(f"  TỔNG KẾT: {name}")
    print(f"{'='*60}")
    n = len(df)
    faith_pass = df["Faithfulness_Pass"].sum()
    relev_pass = df["Relevancy_Pass"].sum()
    faith_avg = df["Faithfulness_Score"].mean()
    relev_avg = df["Relevancy_Score"].mean()

    print(f"  Số câu hỏi: {n}")
    print(f"  Faithfulness Pass: {faith_pass}/{n} ({faith_pass/n:.1%})")
    print(f"  Faithfulness Score TB: {faith_avg:.3f}")
    print(f"  Relevancy Pass: {relev_pass}/{n} ({relev_pass/n:.1%})")
    print(f"  Relevancy Score TB: {relev_avg:.3f}")

    fail_faith = df[~df["Faithfulness_Pass"]]
    fail_relev = df[~df["Relevancy_Pass"]]
    if not fail_faith.empty:
        print(f"\n  ⚠️  Câu FAIL Faithfulness ({len(fail_faith)}):")
        for _, row in fail_faith.iterrows():
            print(f"    - [{row.get('index', '?')}] {row['Question'][:65]}... (Score: {row['Faithfulness_Score']:.2f})")
    if not fail_relev.empty:
        print(f"\n  ⚠️  Câu FAIL Relevancy ({len(fail_relev)}):")
        for _, row in fail_relev.iterrows():
            print(f"    - [{row.get('index', '?')}] {row['Question'][:65]}... (Score: {row['Relevancy_Score']:.2f})")


async def main():
    print("Loading test cases...")
    with open("data/eval_qa.json", "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    llm = GoogleGenAI(model="gemini-3.1-flash-lite")
    max_items = int(os.getenv("EVAL_MAX_ITEMS", str(len(qa_data))))

    combined_results = []

    # === Pipeline 1: Baseline RAG ===
    print("Initializing Baseline RAG...")
    rag = LegalRAG()

    async def baseline_answer(q):
        return rag.query(q)

    df_baseline = await evaluate_pipeline(
        "BASELINE RAG", qa_data, baseline_answer, llm, max_items
    )
    print_summary("BASELINE RAG", df_baseline)
    df_baseline["Pipeline"] = "Baseline RAG"
    df_baseline.insert(0, "index", range(1, len(df_baseline) + 1))
    df_baseline.insert(1, "pipeline_order", "Baseline RAG")
    combined_results.append(df_baseline)

    # === Pipeline 2: Agentic RAG ===
    print("\n\nInitializing LegalAgent...")
    agent = LegalAgent()

    async def agent_answer(q):
        return await run_agent_answer(agent, q)

    df_agent = await evaluate_pipeline(
        "AGENTIC RAG (Agent)",
        qa_data,
        agent_answer,
        llm,
        max_items,
        use_delay=True,
    )
    print_summary("AGENTIC RAG (Agent)", df_agent)
    df_agent["Pipeline"] = "Agentic RAG"
    df_agent.insert(0, "index", range(1, len(df_agent) + 1))
    df_agent.insert(1, "pipeline_order", "Agentic RAG")
    combined_results.append(df_agent)

    # === Comparison ===
    combined = pd.concat(combined_results, ignore_index=True)
    summary = combined.groupby("Pipeline").agg(
        {
            "Faithfulness_Score": "mean",
            "Faithfulness_Pass": "mean",
            "Relevancy_Score": "mean",
            "Relevancy_Pass": "mean",
        }
    )
    summary.columns = [
        "Faithfulness_Score",
        "Faithfulness_Rate",
        "Relevancy_Score",
        "Relevancy_Rate",
    ]
    summary["Faithfulness_Rate"] = summary["Faithfulness_Rate"] * 100
    summary["Relevancy_Rate"] = summary["Relevancy_Rate"] * 100

    print("\n" + "=" * 60)
    print("  SO SÁNH KẾT QUẢ")
    print("=" * 60)
    print(summary.to_string())

    combined.to_csv("data/eval_results.csv", index=False)
    summary.to_csv("data/eval_comparison.csv")
    print(f"\n📄 Kết quả lưu: data/eval_results.csv")
    print(f"📄 So sánh lưu: data/eval_comparison.csv")


if __name__ == "__main__":
    asyncio.run(main())
