# RepoLens AI

An Agentic RAG-based GitHub repository Q&A assistant that ingests public repositories, builds local hybrid search indexes, investigates code with a bounded LangGraph agent, and verifies citations against source files.

## Key Features

- **Safe GitHub Ingestion**: Shallow-clones (`git clone --depth 1`) validated `https://github.com/owner/repository` URLs with size limits, timeout controls, and path-traversal protection.
- **AST & Markdown Chunking**: Extracts Python modules, classes, functions, and methods via `ast` and splits Markdown documents by heading sections while preserving exact line ranges.
- **Local Hybrid Retrieval**: Generates normalized local embeddings (`BAAI/bge-small-en-v1.5`) stored in persistent ChromaDB, paired with identifier-aware (`snake_case` / `camelCase`) BM25 keyword search, Reciprocal Rank Fusion (RRF), and cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Bounded LangGraph Agent**: Uses a `StateGraph` (`search_code` and `read_file` tools) with configurable step, tool-call, and token budgets, supporting both OpenAI (`ChatOpenAI`) and Groq (`ChatGroq`) providers.
- **Citation Verification & Abstention**: Validates every citation against repository paths, line boundaries, tool provenance, and exact source snippets, abstaining when verified evidence is insufficient.
- **Full-Stack Interface**: FastAPI backend with per-repository indexing locks and a minimal Streamlit frontend.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] -->|HTTP| API[FastAPI Backend]
    API --> SVC[Service Layer + Per-Repo Lock]
    SVC --> ING[Ingest: git clone --depth 1]
    SVC --> PARSE[AST & Markdown Parser + Chunker]
    PARSE --> EMB[Local BGE Embeddings + ChromaDB]
    PARSE --> BM25[Identifier-Aware BM25 Index]
    SVC --> AGENT[Bounded LangGraph Agent]
    AGENT -->|search_code| RET[RRF + Cross-Encoder Reranker]
    RET --> EMB
    RET --> BM25
    AGENT -->|read_file| REPO[(Cloned Repository)]
    AGENT --> CIT[Citation Extractor & Verifier]
    CIT --> REPO
```

## Tech Stack

- **Backend & UI**: Python 3.13, FastAPI, Uvicorn, Pydantic, Streamlit
- **Agent & LLMs**: LangGraph, `langchain-openai`, `langchain-groq`
- **Retrieval & Storage**: Sentence Transformers (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`), ChromaDB, `rank-bm25`
- **Tooling & Deployment**: `pytest`, Docker, Docker Compose

## Project Structure

```text
repo-lens-ai/
├── app/
│   ├── agent.py          # Bounded LangGraph StateGraph & tools
│   ├── api.py            # FastAPI endpoints
│   ├── chunker.py        # Semantic chunking & fallback splitting
│   ├── citations.py      # Structured citation extraction & validation
│   ├── config.py         # Environment-based Settings
│   ├── embeddings.py     # Local SentenceTransformer wrapper
│   ├── index.py          # ChromaDB & BM25 persistence/search
│   ├── ingest.py         # Validated shallow git cloning
│   ├── parser.py         # Python AST & Markdown parser
│   ├── retrieve.py       # RRF fusion & cross-encoder reranking
│   └── service.py        # Orchestration & per-repo locking
├── frontend/
│   └── streamlit_app.py  # Streamlit chat UI
├── eval/
│   ├── questions.json    # 60-question evaluation dataset
│   ├── run_eval.py       # Retrieval evaluation script
│   └── agent_vs_baseline.py
├── tests/                # Unit and integration tests
├── .streamlit/config.toml
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── requirements.txt
```

## Setup & Usage

### 1. Local Setup (Windows PowerShell)

```powershell
cd repo-lens-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set your LLM provider and key in `.env`:
- For OpenAI: `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...`, `LLM_MODEL=gpt-4o-mini`
- For Groq: `LLM_PROVIDER=groq`, `GROQ_API_KEY=...`, `LLM_MODEL=openai/gpt-oss-20b`

### 2. Run Locally

Start the FastAPI backend (Terminal 1):

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Start the Streamlit frontend (Terminal 2):

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501` in your browser.

### 3. Run with Docker

```powershell
Copy-Item .env.example .env
docker compose up --build
```

- FastAPI runs on `http://localhost:8000` and Streamlit on `http://localhost:8501`.
- Cloned repositories, ChromaDB, BM25 indexes, and HuggingFace model caches are persisted via Docker volumes.

## API Endpoints

- `GET /health`: Service health check.
- `POST /repositories/index`: Body `{"url": "https://github.com/owner/repository"}`. Clones (if needed), parses, chunks, and indexes the repository.
- `GET /repositories/{repo_id}/status`: Returns clone status, index status, and chunk counts.
- `POST /ask`: Body `{"repo_id": "owner/repository", "question": "..."}`. Runs the agent and returns the answer, abstention status, and verified citations.

## Running Tests

```powershell
pytest -v
```
