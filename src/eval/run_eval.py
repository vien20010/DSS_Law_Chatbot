import os
import sys
import json
import asyncio
import pandas as pd
from dotenv import load_dotenv

# Dùng công cụ đánh giá (Evaluators) MẶC ĐỊNH của LlamaIndex thay vì Ragas!
# Không còn lỗi dependency, hoàn hảo tương thích với Gemini và hệ thống hiện tại.
from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
from llama_index.llms.google_genai import GoogleGenAI

# Thêm thư mục root vào sys.path để import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.retrieval.baseline_rag import LegalRAG

load_dotenv()

async def run_evaluation():
    print("Loading test cases from data/eval_qa.json...")
    with open("data/eval_qa.json", "r", encoding="utf-8") as f:
        qa_data = json.load(f)
        
    print("Initializing Baseline LegalRAG...")
    rag = LegalRAG()
    
    # Khởi tạo Giám khảo (Evaluators) với Gemini
    print("\nInitializing Evaluators with Gemini-3.1-flash-lite...")
    llm = GoogleGenAI(model="gemini-3.1-flash-lite")
    faithfulness_evaluator = FaithfulnessEvaluator(llm=llm)
    relevancy_evaluator = RelevancyEvaluator(llm=llm)
    
    results_list = []
    
    print("Running LlamaIndex Evaluation (this may take a minute)...\n")
    for idx, item in enumerate(qa_data):
        q = item["question"]
        print(f"[{idx+1}/{len(qa_data)}] Evaluating Q: {q}")
        
        # 1. Pipeline 1 (Baseline) trả lời
        response = rag.query(q)
        
        # 2. Đánh giá Faithfulness (Không bịa đặt ngoài tài liệu)
        faith_eval = await faithfulness_evaluator.aevaluate_response(response=response)
        
        # 3. Đánh giá Answer Relevancy (Trả lời đúng trọng tâm câu hỏi)
        rel_eval = await relevancy_evaluator.aevaluate_response(query=q, response=response)
        
        # Lưu kết quả
        results_list.append({
            "Question": q,
            "Answer": str(response),
            "Faithfulness_Pass": faith_eval.passing,
            "Faithfulness_Score": faith_eval.score,
            "Relevancy_Pass": rel_eval.passing,
            "Relevancy_Score": rel_eval.score
        })
        print(f"  -> Faithfulness: {'PASS' if faith_eval.passing else 'FAIL'} (Score: {faith_eval.score})")
        print(f"  -> Relevancy: {'PASS' if rel_eval.passing else 'FAIL'} (Score: {rel_eval.score})")
        
    print("\n=== EVALUATION SUMMARY ===")
    df = pd.DataFrame(results_list)
    print(df[["Faithfulness_Pass", "Relevancy_Pass"]].value_counts().to_string())
    
    df.to_csv("data/eval_results.csv", index=False)
    print("\nDetailed results saved to data/eval_results.csv")

if __name__ == "__main__":
    asyncio.run(run_evaluation())
