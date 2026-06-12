import os
import sys
import json
import time
import csv
import asyncio
import warnings
warnings.filterwarnings(
    "ignore", message="`langchain-community` is being sunset")
warnings.filterwarnings(
    "ignore", message="Importing .* from 'ragas.metrics' is deprecated")
warnings.filterwarnings(
    "ignore", message="LlamaIndexEmbeddingsWrapper is deprecated")

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")))

try:
    import nest_asyncio
    nest_asyncio.apply()
except (ValueError, RuntimeError, ImportError):
    warnings.warn("nest_asyncio not applied", stacklevel=2)

import pandas as pd
from dotenv import load_dotenv

from openai import OpenAI
import instructor
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from src.retrieval.baseline_rag import LegalRAG

load_dotenv()

RATE_LIMIT_DELAY = 6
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


def gather_ragas_data_baseline(qa_data: list[dict]) -> pd.DataFrame:
    """
    Build RAGAS dataset for Baseline RAG using cached answers + fresh retrieval.
    """
    print(f"\n{'='*60}")
    print("  BASELINE RAG — GATHERING DATA FOR RAGAS")
    print(f"{'='*60}")

    rag = LegalRAG()
    retriever = rag.index.as_retriever(similarity_top_k=3)

    # Load cached baseline answers
    cached_path = "data/baseline_answers.csv"
    if os.path.exists(cached_path):
        cached = pd.read_csv(cached_path)
        print(
            f"  Using cached answers from {cached_path} ({len(cached)} rows)")
    else:
        print(f"  No cached answers found. Run run_baseline_only.py first.")
        return pd.DataFrame()

    rows = []
    for idx, item in enumerate(qa_data):
        q = item["question"]
        print(f"[{idx+1}/{len(qa_data)}] {q[:55]}...", end=" ", flush=True)

        # Get answer from cache
        match = cached[cached["question"] == q]
        answer = str(match.iloc[0]["answer"]) if not match.empty else ""

        # Get fresh retrieval contexts
        try:
            retrieved_nodes = retriever.retrieve(q)
            contexts = [n.node.get_text() for n in retrieved_nodes]
        except Exception:
            contexts = []

        rows.append({
            "user_input": q,
            "response": answer,
            "retrieved_contexts": json.dumps(contexts, ensure_ascii=False),
            "reference": item["ground_truth"],
        })
        print(f"✅ ({len(answer)} chars, {len(contexts)} chunks)", flush=True)

    return pd.DataFrame(rows)


async def gather_ragas_data_agent(qa_data: list[dict]) -> pd.DataFrame:
    """
    Build RAGAS dataset for Agentic RAG by running agent.chat() per question.
    """
    print(f"\n{'='*60}")
    print("  AGENTIC RAG — GATHERING DATA FOR RAGAS")
    print(f"{'='*60}")

    from src.agent.legal_agent import LegalAgent
    agent = LegalAgent()
    rag = LegalRAG()
    retriever = rag.index.as_retriever(similarity_top_k=3)

    rows = []
    for idx, item in enumerate(qa_data):
        q = item["question"]
        print(f"[{idx+1}/{len(qa_data)}] {q[:55]}...", end=" ", flush=True)

        try:
            response = agent.chat(q)
            response_text = str(getattr(response, "response", str(response)))
        except Exception as e:
            print(f"❌ {str(e)[:60]}", flush=True)
            response_text = f"ERROR: {e}"

        # Get law chunks as retrieved_contexts
        try:
            retrieved_nodes = retriever.retrieve(q)
            contexts = [n.node.get_text() for n in retrieved_nodes]
        except Exception:
            contexts = []

        rows.append({
            "user_input": q,
            "response": response_text,
            "retrieved_contexts": json.dumps(contexts, ensure_ascii=False),
            "reference": item["ground_truth"],
        })
        if "ERROR" not in response_text:
            print(
                f"✅ ({len(response_text)} chars, {len(contexts)} chunks)", flush=True)

        if idx < len(qa_data) - 1:
            await asyncio.sleep(RATE_LIMIT_DELAY)

    return pd.DataFrame(rows)


def run_ragas_eval(df_data: pd.DataFrame, pipeline_name: str) -> pd.DataFrame:
    """
    Run RAGAS evaluation on pre-built dataset (no query engine needed).
    Uses llm_factory + GoogleEmbeddings 
    """
    from ragas.evaluation import evaluate as ragas_evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.llms import llm_factory
    from ragas.embeddings import LlamaIndexEmbeddingsWrapper
    from ragas.run_config import RunConfig
    import json as _json

    print(f"\n{'='*60}")
    print(f"  RAGAS EVAL — {pipeline_name}")
    print(f"{'='*60}")

    # Create RAGAS-compatible LLM + embeddings (OpenAI client via Gemini endpoint)
    raw_client = OpenAI(
        api_key=os.getenv("GOOGLE_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    client = instructor.from_openai(raw_client)
    ragas_llm = llm_factory("gemini-3.1-flash-lite",
                            client=client, provider="google")
    ragas_emb = LlamaIndexEmbeddingsWrapper(
        GoogleGenAIEmbedding(model_name="gemini-embedding-001"))

    metrics = [faithfulness, answer_relevancy]
    has_context = df_data["retrieved_contexts"].notna().any() and not (
        df_data["retrieved_contexts"] == "[]").all()
    has_reference = df_data["reference"].notna().any()
    if has_context and has_reference:
        metrics.extend([context_precision, context_recall])
        print(f"  Using 4 metrics: faithfulness, answer_relevancy, context_precision, context_recall")
    else:
        print(f"  Using 2 metrics: faithfulness, answer_relevancy (missing contexts or references)")

    samples = []
    for _, row in df_data.iterrows():
        ctx_str = row.get("retrieved_contexts", "[]")
        try:
            contexts = _json.loads(ctx_str) if isinstance(ctx_str, str) else []
        except (json.JSONDecodeError, TypeError):
            contexts = []

        samples.append(SingleTurnSample(
            user_input=str(row["user_input"]),
            response=str(row["response"]),
            retrieved_contexts=contexts if contexts else None,
            reference=str(row["reference"]) if row.get("reference") else None,
        ))

    dataset = EvaluationDataset(samples)

    try:
        result = ragas_evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=ragas_emb,
            show_progress=True,
            raise_exceptions=False,
            batch_size=1,
            run_config=RunConfig(max_workers=1, max_retries=10, timeout=300),
        )
        df_result = result.to_pandas()
        df_result.insert(0, "index", range(1, len(df_result) + 1))
        df_result.insert(1, "pipeline", pipeline_name)
        print(
            f"\n✅ {pipeline_name} — RAGAS eval complete: {len(df_result)} questions")

        # Save partial results immediately
        partial_path = f"data/eval_ragas_partial_{pipeline_name.replace(' ', '_').lower()}.csv"
        text_cols = {"user_input", "response",
                     "reference", "retrieved_contexts"}
        score_cols = [c for c in df_result.columns if c not in text_cols]
        df_result[score_cols].to_csv(
            partial_path, index=False, quoting=csv.QUOTE_ALL)
        print(f"  Partial results saved to {partial_path}")

        return df_result
    except Exception as e:
        print(f"\n❌ {pipeline_name} eval failed: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()


def print_comparison(dfs: list[pd.DataFrame], names: list[str]):
    print(f"\n{'='*60}")
    print("  SO SÁNH KẾT QUẢ — RAGAS")
    print(f"{'='*60}")

    if not dfs:
        return

    combined = pd.concat(dfs, ignore_index=True) if len(
        dfs) > 1 else dfs[0].copy()

    # Find numeric score columns
    exclude = {"index", "pipeline", "user_input",
               "response", "reference", "retrieved_contexts"}
    score_cols = [c for c in combined.columns if c not in exclude and combined[c].dtype in (
        "float64", "int64", "float32")]

    if not score_cols:
        print("No numeric score columns found.")
        print("Available columns:", list(combined.columns))
        return

    if len(names) > 1:
        summary = combined.groupby("pipeline")[score_cols].mean()
        print(summary.to_string(float_format="%.4f"))
    else:
        print(f"Pipeline: {names[0]}")
        print(combined[score_cols].describe().to_string())

    # Per-question failures
    for pipe_name in names:
        df_sub = combined[combined["pipeline"] ==
                          pipe_name] if len(names) > 1 else combined
        print(f"\n  🔷 {pipe_name}:")
        any_fail = False
        for col in score_cols:
            vals = pd.to_numeric(df_sub[col], errors="coerce")
            fail_mask = vals < 0.5
            if fail_mask.any():
                any_fail = True
                print(f"    ⚠️  {col} < 0.5: {fail_mask.sum()}/{len(df_sub)}")
                for _, row in df_sub[fail_mask].iterrows():
                    idx = row.get("index", "?")
                    q = str(row.get("user_input", ""))[:60]
                    print(f"      [{idx}] {q} (score: {row.get(col, 'N/A')})")
        if not any_fail:
            print(f"    ✅ Tất cả metrics đều đạt (>0.5)")

    return combined


async def main():
    import sys as _sys
    mode = _sys.argv[1] if len(_sys.argv) > 1 else "all"

    print("Loading test cases...")
    with open("data/eval_qa.json", "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    max_items = int(os.getenv("EVAL_MAX_ITEMS", str(len(qa_data))))
    qa_subset = qa_data[:max_items]

    df_baseline_data = pd.DataFrame()
    df_agent_data = pd.DataFrame()

    if mode in ("all", "gather-baseline"):
        df_baseline_data = gather_ragas_data_baseline(qa_subset)
        df_baseline_data.to_csv(
            "data/ragas_baseline_data.csv", index=False, quoting=csv.QUOTE_ALL)
        print(f"📄 Dữ liệu Baseline lưu: data/ragas_baseline_data.csv")

    if mode in ("all", "gather-agent"):
        df_agent_data = await gather_ragas_data_agent(qa_subset)
        df_agent_data.to_csv("data/ragas_agent_data.csv",
                             index=False, quoting=csv.QUOTE_ALL)
        print(f"📄 Dữ liệu Agent lưu: data/ragas_agent_data.csv")

    if mode in ("all", "eval"):
        # Load pre-gathered data if not already in memory
        if df_baseline_data.empty and os.path.exists("data/ragas_baseline_data.csv"):
            df_baseline_data = pd.read_csv("data/ragas_baseline_data.csv")
        if df_agent_data.empty and os.path.exists("data/ragas_agent_data.csv"):
            df_agent_data = pd.read_csv("data/ragas_agent_data.csv")

        results = []
        names = []

        if not df_baseline_data.empty and "response" in df_baseline_data.columns:
            df_br = run_ragas_eval(df_baseline_data, "Baseline RAG")
            if not df_br.empty:
                results.append(df_br)
                names.append("Baseline RAG")

        if not df_agent_data.empty and "response" in df_agent_data.columns:
            df_ar = run_ragas_eval(df_agent_data, "Agentic RAG")
            if not df_ar.empty:
                results.append(df_ar)
                names.append("Agentic RAG")

        if results:
            combined = print_comparison(results, names)
            # Only keep index, pipeline, and numeric score columns (drop long text fields)
            text_cols = {"user_input", "response",
                         "reference", "retrieved_contexts"}
            score_cols = [c for c in combined.columns if c not in text_cols]
            combined[score_cols].to_csv(
                "data/eval_ragas_results.csv", index=False, quoting=csv.QUOTE_ALL)
            print(
                f"\n📄 Kết quả lưu: data/eval_ragas_results.csv ({len(score_cols)} columns)")
        else:
            print("\n❌ Không có kết quả nào để lưu.")
    else:
        print(
            f"\n✅ Phase '{mode}' complete. Run 'eval-ragas eval' to run RAGAS scoring.")


if __name__ == "__main__":
    asyncio.run(main())
