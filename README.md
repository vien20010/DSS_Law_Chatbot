# ⚖️ DSS Law Chatbot - Agentic RAG for Vietnamese Labor Law

This is a Legal Question-Answering System (Decision Support System) for Vietnamese Labor Law utilizing an **Agentic RAG** (Retrieval-Augmented Generation) architecture.
The system not only extracts legal context from an internal database but also autonomously performs Web Searches to find real-world case studies (from Tuoi Tre News) to cross-reference and verify information.

## 🌟 Key Features

- **Multi-source Agentic RAG:** Uses the `ReActAgent` architecture (LlamaIndex Workflow) combined with a Database Query Tool (Vector DB) and a Web Search Tool (DuckDuckGo Search + Web Scraper).
- **Intelligent Reasoning Flow:** The Agent is strictly configured to follow a specific flow: *Search the law database first -> Search news articles for real-world verification -> Provide the final recommendation*.
- **Real-time Interactive UI:** A Streamlit interface that clearly displays each reasoning step (Thought Process) and formats the final output into 3 standard blocks (Legal Basis, Recommendation, Real-world Verification).
- **Native Evaluation:** Integrates LlamaIndex Native Evaluators to measure Faithfulness and Answer Relevancy, ensuring accuracy and preventing hallucination.

## 🛠️ System Requirements

- Python 3.10 or higher
- Google Gemini API Key (`gemini-3.1-pro` / `gemini-3.1-flash-lite` and the embedding model `gemini-embedding-001`)

## 🚀 Installation Guide

**1. Clone the repository:**
```bash
git clone https://github.com/vien20010/DSS_Law_Chatbot.git
cd DSS_Law_Chatbot
```

**2. Create a virtual environment and install dependencies:**
```bash
python -m venv venv
source venv/bin/activate  # (On Windows use: venv\Scripts\activate)
pip install -r requirements.txt
```

**3. Configure environment variables:**
Create a `.env` file in the root directory of the project and add your Google API Key:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
OPENAI_LIKE_API_KEY=your_openailike_api_key_here
LEGAL_AGENT="GoogleGenAI" # GoogleGenAI or OpenAILike
```

## 📚 Usage Instructions

### Step 1: Ingest Legal Data (Embeddings) into ChromaDB
The project provides a small test file `data/mock_law.csv` (10 documents) and the full dataset `data/dataset_luat_lao_dong.csv` (over 480 documents).

By default, the system uses the Mock file for testing. To ingest the data into the Vector Database, run:
```bash
python src/retrieval/ingest_data.py
```
*(If you want to ingest the entire dataset, change the `csv_path` variable in `ingest_data.py` to `data/dataset_luat_lao_dong.csv` and re-run the command above)*.

### Step 2: Run the Chatbot Interface (Streamlit UI)
To launch the interactive user interface:
```bash
streamlit run app.py
```
Your web browser will automatically open at `http://localhost:8501`.

### Step 3: Quality Evaluation (Evaluation)
To score the Baseline RAG system (measuring accuracy and relevance) using the Test Set:
```bash
python src/eval/run_eval.py
```
The detailed evaluation results will be printed in the Terminal and saved to `data/eval_results.csv`.

## 📂 Directory Structure

```text
DSS_Law_Chatbot/
├── app.py                      # Main Streamlit UI application
├── project_plan.md             # Project development plan
├── requirements.txt            # Python dependencies
├── data/                       # Raw CSV data and test sets
├── vector_db/                  # (Generated) ChromaDB storage directory
└── src/
    ├── agent/                  # ReAct Agent initialization, Prompts, Web Search Tools
    ├── eval/                   # Evaluation scripts
    └── retrieval/              # VectorDB creation and Baseline RAG logic
```

## 📝 License
This project was developed for educational and research purposes (Decision Support System Midterm Project).
