# SYSTEM PROMPT & PROJECT PLAN FOR AI CODING ASSISTANT

## 1. PROJECT CONTEXT
You are an expert Senior AI/Python Developer assisting me in building a "Data-driven Decision Support System for Vietnamese Labor Law" (Hệ thống Hỗ trợ ra quyết định Luật Lao động) using **LlamaIndex**. 
- **Current State:** I have already extracted and cleaned the data into `data/dataset_luat_lao_dong.csv` (containing 483 legal documents with HTML content) by using `eda_legal_data.py`.
- **Goal:** Build an Agentic RAG system that retrieves legal documents and searches the web for real-world case studies to provide actionable recommendations.
- **Workflow:** We will use a "Vertical Slicing" (Antigravity) approach. We will build **Pipeline 1 (Baseline RAG)** first for my upcoming Midterm presentation, testing the flow with a small subset of the real data. Later, we will upgrade it to **Pipeline 2 (Agentic RAG)**.


## 2. TECH STACK & REQUIREMENTS
- **Core Framework:** `llama-index` (for Agent and RAG pipeline) [4, 5].
- **Frontend UI:** `streamlit` [3].
- **Vector Database:** `chromadb` (local storage) [6].
- **Data Processing:** `pandas`, `beautifulsoup4` (for Semantic HTML Chunking) [6].
- **Evaluation:** `ragas` [7].
- **Tools for Agent:** `DuckDuckGo Search API` and Web Scraper (e.g., `trafilatura` or `beautifulsoup4`) [8].

## 3. FOLDER STRUCTURE
Strictly follow this structure when generating code [9]:
├── data/                  # Contains raw CSV/Parquet from HuggingFace
├── vector_db/             # Local ChromaDB storage
├── src/
│   ├── retrieval/         # Data preprocessing, Chunking, LlamaIndex VectorStore setup
│   ├── agent/             # LlamaIndex ReActAgent, Tool Calling, System Prompts
│   ├── ui/                # Streamlit interface components
│   └── eval/              # Evaluation scripts using RAGAS
├── app.py                 # Main Streamlit entry point
├── requirements.txt       # Dependencies
└── project_plan.md        # This file

## 4. EXECUTION PLAN (SPRINTS) - SOLO ANTIGRAVITY WORKFLOW
Do not implement all phases at once. Wait for my instruction to proceed to the next phase.

### 🏁 SPRINT 1: THE SKELETON (Skeleton & Mock Data)
*Objective: Get the web UI running and connect the LLM API.*
- [x] **Setup:** Create a virtual environment (venv), install `llama-index`, `streamlit`, `pandas`, `beautifulsoup4`. Create file `requirements.txt` to install dependencies easily.
- [x] **Data Extraction:** Run the EDA script, successfully export the `dataset_luat_lao_dong.csv` file (483 documents).
- [x] **Data Mocking:** Extract the first 10 rows from `dataset_luat_lao_dong.csv` to create `mock_law.csv` for quick flow testing.
- [x] **LLM Test:** Write a small function calling the LLM (OpenAI/Groq/Gemini) via LlamaIndex to verify if the API key works.
- [x] **UI First:** Build `app.py` using Streamlit with a simple chat interface that takes a user query and returns a dummy response.

### 🛠️ SPRINT 2: BASELINE RAG (Midterm Report Preparation)
*Objective: Ingest real data into LlamaIndex, complete Pipeline 1, and return accurate legal answers.*
- [x] **Semantic Chunking:** Write a script to read the `content_html` column from the CSV file. Use `BeautifulSoup` to parse the HTML tags (Chương -> Điều) into semantic chunks.
- [x] **Node Creation & Metadata:** Convert these text chunks into LlamaIndex `Node` objects. Attach metadata (e.g., `tinh_trang_hieu_luc`, `loai_van_ban`, `ten_van_ban`) to each Node.
- [x] **Vector DB:** Embed these Nodes and store them in the `vector_db` directory using ChromaDB.
- [x] **Retrieval:** Write `baseline_rag.py`, initialize `VectorStoreIndex`, and configure semantic retrieval prioritizing "Còn hiệu lực" (valid) documents.
- [x] **UI Integration:** Connect `baseline_rag.py` to `app.py` so the web app can answer using real law data.

### 🤖 SPRINT 3: AGENTIC EVOLUTION (Upgrade to Agent)
*Objective: Integrate Source 2 (News/Web) to fulfill the Multi-source requirement.*
- [x] **Tool 1:** Wrap the RAG pipeline from Sprint 2 into a LlamaIndex `QueryEngineTool`.
- [x] **Tool 2 & 3:** Write functions to call DuckDuckGo Search API and a Web Scraper, converting them into LlamaIndex Tools.
- [x] **The Brain:** Initialize a LlamaIndex `ReActAgent`. Load the 3 Tools and write a System Prompt enforcing the Agent to: "Always search the law database first, then search real-world case studies in the news to verify".
- [x] **UI Integration:** Connect this Agent flow to Streamlit, streaming the reasoning steps (Thought Process) to the UI.

### ⚖️ SPRINT 4: THE JUDGE (RAGAS Evaluation & Tuning)
*Objective: Generate metrics proving Pipeline 2 (Agent) outperforms Pipeline 1 (Baseline).*
- [ ] Create a test set of 30-50 Ground Truth questions.
- [ ] Set up the **RAGAS** framework to run both Pipelines and extract *Faithfulness* and *Answer Relevance* scores.
- [ ] **Prompt Tuning:** Refine Tool Descriptions so the Agent avoids hallucinating or calling the wrong tool.

### 🎬 SPRINT 5: FINAL SHOWCASE (Midterm & Final Presentation)
- [ ] **UI Polish:** Ensure Streamlit clearly displays 3 distinct blocks: Recommendation (Lời khuyên), Legal Basis (Luật áp dụng), and Verification Link (Link kiểm chứng thực tế).
- [ ] **Export Metrics:** Update Hit Rate and RAGAS metrics on the presentation slides along with a Trade-off comparison table.
- [ ] Record a demo video of the live system running.

### 📝 FUTURE BACKLOG (Post-Midterm)
- [ ] **Full Dataset Ingestion:** Switch the embedding model from GoogleGenAI to a local Open-Source model (e.g., `HuggingFaceEmbedding` with `keepitreal/vietnamese-sbert` or `BAAI/bge-m3`). This will allow us to ingest the full 483 documents from `dataset_luat_lao_dong.csv` without hitting the Gemini Free Tier API rate limits and costs.