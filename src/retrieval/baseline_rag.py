import os
import warnings

# Gracefully handle nest_asyncio — Streamlit uses uvloop which can't be patched
try:
    import nest_asyncio
    nest_asyncio.apply()
except (ValueError, RuntimeError, ImportError):
    warnings.warn(
        "nest_asyncio not applied (expected under Streamlit/uvloop)", stacklevel=2)

import chromadb
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.llms.openai_like import OpenAILike
from llama_index.core import Settings

# Load environment variables
load_dotenv()


class LegalRAG:
    def __init__(self, db_path: str | None = None, collection_name: str | None = None):
        print("Initializing LegalRAG...")

        # Configure global settings
        if os.getenv("LEGAL_AGENT", "GoogleGenAI") == "GoogleGenAI":
            # Option A: use Gemini directly instead.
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

        # We use gemini-embedding-001 for retrieval
        embed_model = GoogleGenAIEmbedding(model_name="gemini-embedding-001")

        Settings.llm = llm
        Settings.embed_model = embed_model

        # Load ChromaDB — overridable via args or env so eval can point at a
        # different corpus (e.g. the modern labor-law set) without touching the app.
        db_path = db_path or os.getenv("LEGAL_RAG_DB_PATH", "./vector_db")
        collection_name = collection_name or os.getenv(
            "LEGAL_RAG_COLLECTION", "vietnamese_labor_law")
        if not os.path.exists(db_path):
            raise FileNotFoundError(
                f"Vector DB not found at {db_path}. Please run ingest_data.py first.")

        db = chromadb.PersistentClient(path=db_path)
        chroma_collection = db.get_collection(collection_name)

        # Set up VectorStoreIndex
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

        # Load index
        self.index = VectorStoreIndex.from_vector_store(
            vector_store,
        )

        # Create Query Engine
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=3
        )
        print("LegalRAG initialized successfully!")

    def query(self, user_question: str):
        """
        Query the RAG pipeline.
        """
        response = self.query_engine.query(user_question)
        return response


if __name__ == "__main__":
    # Test
    try:
        rag = LegalRAG()
        test_q = "Nghỉ phép năm được quy định như thế nào?"
        print(f"Q: {test_q}")
        ans = rag.query(test_q)
        print(f"A: {ans}")
    except Exception as e:
        print(f"Error: {e}")
