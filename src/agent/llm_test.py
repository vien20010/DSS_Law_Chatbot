import os
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.llms.openai_like import OpenAILike
from dotenv import load_dotenv

# Load environment variables (e.g., GOOGLE_API_KEY)
load_dotenv()

def test_llm():
    try:
        if os.getenv("LEGAL_AGENT", "GoogleGenAI") == "GoogleGenAI":
            # Option A: use GoogleGenAI.
            llm = GoogleGenAI(model="gemini-3.1-flash-lite")
        else:
            # Option B: use an OpenAI-compatible local gateway.
            llm = OpenAILike(
                model=os.getenv("OPENAI_LIKE_MODEL", "cx/gpt-5.4-mini"),
                api_base=os.getenv("OPENAI_LIKE_API_BASE", "http://localhost:20128/v1"),
                api_key=os.getenv("OPENAI_LIKE_API_KEY", ""),
                is_chat_model=True,
                is_function_calling_model=False,
                context_window=int(os.getenv("OPENAI_LIKE_CONTEXT_WINDOW", "128000")),
            )

        # Test response
        response = llm.complete("Hello! Please introduce yourself as a legal AI assistant in exactly one short sentence in Vietnamese.")
        print("LLM Response:", response)
        
    except Exception as e:
        print("Error connecting to LLM:", e)

if __name__ == "__main__":
    test_llm()
