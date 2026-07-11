"""Bước 4 — Ingest các Điều luật lao động (thangvip) vào ChromaDB riêng.

DB: vector_db_labor / collection labor_law.
Metadata so_ky_hieu = article_id (cấp Điều) để khớp relevant_docs trong eval_qa.json.

Chạy:
    python -m src.eval.dataset_builder.ingest_labor_corpus
"""

import os
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../")))

import chromadb
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

from src.eval.dataset_builder import config
from src.eval.dataset_builder.build_labor_eval import load_selected_rows, unique_articles

load_dotenv()


def build_nodes(articles: list[dict]) -> list[TextNode]:
    splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=150)
    nodes = []
    for art in articles:
        text = art["article_content"].strip()
        if not text:
            continue
        chunks = splitter.split_text(text) if len(text.split()) > 800 else [text]
        for i, chunk in enumerate(chunks):
            node = TextNode(
                text=chunk,
                metadata={
                    # so_ky_hieu = khóa gold cấp Điều -> measure_retrieval.py khớp trực tiếp
                    "so_ky_hieu": art["article_id"],
                    "van_ban": art["so_hieu"],
                    "ten_van_ban": art["doc_name"],
                    "dieu": art["article_no"],
                    "tinh_trang_hieu_luc": "Còn hiệu lực",
                    "chunk_id": f"{art['article_id']}_chunk_{i}",
                    "source": "thangvip",
                },
            )
            node.excluded_embed_metadata_keys = [
                "chunk_id", "van_ban", "dieu", "source", "ten_van_ban",
                "tinh_trang_hieu_luc",
            ]
            nodes.append(node)
    return nodes


def main():
    sub = load_selected_rows()
    articles = unique_articles(sub)
    print(f"Số Điều duy nhất: {len(articles)}")

    nodes = build_nodes(articles)
    print(f"Tạo {len(nodes)} node.")

    os.makedirs(config.LABOR_DB_PATH, exist_ok=True)
    db = chromadb.PersistentClient(path=config.LABOR_DB_PATH)
    # Tạo mới sạch sẽ (xóa collection cũ nếu chạy lại)
    try:
        db.delete_collection(config.LABOR_COLLECTION)
        print(f"Đã xóa collection cũ '{config.LABOR_COLLECTION}'.")
    except Exception:
        pass
    chroma_collection = db.get_or_create_collection(config.LABOR_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    embed_model = GoogleGenAIEmbedding(model_name="gemini-embedding-001")
    print("Embedding & ingesting (gemini-embedding-001)...")
    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )
    print(f"\n✅ Ingest xong -> {config.LABOR_DB_PATH}/{config.LABOR_COLLECTION} "
          f"({chroma_collection.count()} vectors)")
    print(f"   Eval trỏ tới DB này qua env:")
    print(f"     export LEGAL_RAG_DB_PATH={config.LABOR_DB_PATH}")
    print(f"     export LEGAL_RAG_COLLECTION={config.LABOR_COLLECTION}")


if __name__ == "__main__":
    main()
