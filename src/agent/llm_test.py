import os
from llama_index.llms.google_genai import GoogleGenAI
from dotenv import load_dotenv

# Load environment variables (e.g., GOOGLE_API_KEY)
load_dotenv()

def test_llm():
    try:
        # Initialize GoogleGenAI using Google's generative AI models (free-tier available)
        # It automatically uses the GOOGLE_API_KEY environment variable.
        # We use gemini-3.1-flash-lite as a lightweight alternative to avoid high-demand 503 errors.
        llm = GoogleGenAI(model="gemini-3.1-flash-lite")
        
        # Test response
        response = llm.complete("Hello! Please introduce yourself as a legal AI assistant in exactly one short sentence in Vietnamese.")
        print("LLM Response:", response)
        
    except Exception as e:
        print("Error connecting to LLM:", e)

if __name__ == "__main__":
    test_llm()
