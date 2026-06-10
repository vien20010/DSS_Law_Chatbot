import os
import re
import pandas as pd
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import chromadb

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

# Load environment variables
load_dotenv()

def parse_html_to_chunks(html_content):
    """
    Parse HTML content and split it into semantic chunks (by 'Điều' - Article).
    """
    soup = BeautifulSoup(html_content, "html.parser")
    text = soup.get_text(separator="\n", strip=True)
    
    # Split the text whenever a new line starts with "Điều [number]" or "ĐIỀU [number]"
    parts = re.split(r'(?=\n(?:Điều|ĐIỀU)\s+\d+)', text)
    
    # Fallback to SentenceSplitter if any chunk is extraordinarily long
    parser = SentenceSplitter(chunk_size=1024, chunk_overlap=150)
    
    final_chunks = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # If the chunk has more than 800 words, split it further
        if len(part.split()) > 800:
            sub_chunks = parser.split_text(part)
            final_chunks.extend(sub_chunks)
        else:
            final_chunks.append(part)
            
    return final_chunks

def ingest_mock_data():
    csv_path = "data/mock_law.csv"
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}. Please run mock_data.py first.")
        return
        
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    nodes = []
    
    for idx, row in df.iterrows():
        title = str(row.get('title', ''))
        so_ky_hieu = str(row.get('so_ky_hieu', ''))
        tinh_trang_hieu_luc = str(row.get('tinh_trang_hieu_luc', ''))
        loai_van_ban = str(row.get('loai_van_ban', ''))
        html_content = str(row.get('content_html', ''))
        
        # Skip empty content
        if not html_content or html_content == 'nan':
            continue
            
        chunks = parse_html_to_chunks(html_content)
        
        for chunk_idx, chunk_text in enumerate(chunks):
            # Create a LlamaIndex TextNode
            node = TextNode(
                text=chunk_text,
                metadata={
                    "title": title,
                    "so_ky_hieu": so_ky_hieu,
                    "loai_van_ban": loai_van_ban,
                    "tinh_trang_hieu_luc": tinh_trang_hieu_luc,
                    "chunk_id": f"{so_ky_hieu}_chunk_{chunk_idx}"
                }
            )
            # Exclude some metadata from embedding to focus on the content
            node.excluded_embed_metadata_keys = ["chunk_id", "loai_van_ban"]
            nodes.append(node)
            
    print(f"Created {len(nodes)} semantic nodes from {len(df)} legal documents.")
    
    # Initialize ChromaDB
    db_path = "./vector_db"
    if not os.path.exists(db_path):
        os.makedirs(db_path)
        
    print(f"Initializing ChromaDB at {db_path}...")
    db = chromadb.PersistentClient(path=db_path)
    
    # Get or create collection
    chroma_collection = db.get_or_create_collection("vietnamese_labor_law")
    
    # Assign Chroma as the vector store
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # Initialize Embedding Model
    print("Initializing Google GenAI Embedding model (gemini-embedding-001)...")
    embed_model = GoogleGenAIEmbedding(model_name="gemini-embedding-001")
    
    # Ingest nodes into VectorStoreIndex
    print("Ingesting nodes into VectorStoreIndex...")
    index = VectorStoreIndex(
        nodes, 
        storage_context=storage_context, 
        embed_model=embed_model,
        show_progress=True
    )
    
    print("Ingestion completed successfully! Data is now in ChromaDB.")

if __name__ == "__main__":
    ingest_mock_data()
