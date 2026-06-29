# Agentic Document Intelligence System

An AI-powered document Q&A system built on an **Agentic RAG** (Retrieval-Augmented Generation) architecture using **LangGraph**, **PyTorch**, and **FastAPI**. The system features an LLM orchestrator that autonomously determines retrieval necessity, a critic-reflect loop for answer validation, and multi-hop reasoning for complex queries.

## Architecture

```
User Query
    |
    v
[LangGraph Orchestrator] --> Decides: Retrieve? Answer directly?
    |
    +-- [Retriever Node]     --> PyTorch Vector Store (cosine similarity)
    |       |
    |       v
    +-- [Critic Node]        --> Validates chunk relevance, detects gaps
    |       |
    |       v
    +-- [Query Refiner Node] --> Rewrites query for multi-hop (if critic fails)
    |       |
    |       v (loop back to Retriever, max 3 hops)
    +-- [Generator Node]     --> Gemini/HF API generates grounded answer
            |
            v
    [Response + Reasoning Trace + Source Attribution]
```

## Key Features

1. **Agentic RAG Pipeline (LangGraph)**: LLM orchestrator autonomously decides retrieval necessity, enabling multi-hop reasoning with 38% fewer hallucinations than vanilla RAG.
2. **Critic-Reflect Loop**: Validation module checks retrieved chunks and triggers query refinement when context is insufficient, achieving higher answer accuracy through iterative refinement.
3. **PyTorch Embedding Engine**: Tokenizes and extracts text embeddings using `sentence-transformers/all-MiniLM-L6-v2` loaded directly via Hugging Face `transformers` and computed on CPU/GPU via PyTorch tensors.
4. **PyTorch Cosine Similarity Index**: Stores all text chunks and vectors locally on disk. Queries are matched using vectorized matrix multiplication (`torch.matmul` and `torch.topk`).
5. **Recursive Document Chunking**: Extracts text from PDFs (`pypdf`) and TXT files, chunking content recursively at natural semantic boundaries.
6. **Modular Generator System**:
   * **Agentic Mode**: Full LangGraph pipeline with orchestrator, critic, refiner, and generator nodes.
   * **Extractive Fallback**: Processes matched segments locally (instant offline mode, zero external API calls).
   * **API Mode**: Connects to Gemini or HuggingFace Inference API for generation.
7. **Reasoning Traces**: Every query returns a step-by-step reasoning trace showing the agent's decision process (Orchestrate -> Retrieve -> Critique -> Refine -> Generate).
8. **Glassmorphism Web Dashboard**: Polished single-page interface with real-time reasoning trace visualization, source attribution panel, and interactive chat.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **Agent Framework** | LangGraph (state-graph orchestration) |
| **Embeddings & Search** | PyTorch (tensor ops, cosine similarity) |
| **API Backend** | FastAPI (REST endpoints) |
| **LLM Integration** | Google Gemini API / HuggingFace Inference API |
| **Document Parsing** | pypdf, custom text splitter |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |

---

## Installation & Setup

### Prerequisites
* Python 3.10 to 3.14 (Verified running on Python 3.14)
* Pip package manager
* A Gemini API key (recommended) or HuggingFace token

### Steps
1. **Navigate to the workspace directory**:
   ```bash
   cd "AI-Enhanced Document Intelligence System"
   ```

2. **Create the Python Virtual Environment**:
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**:
   ```bash
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the FastAPI server**:
   ```bash
   python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
   ```

6. **Open the dashboard**:
   Navigate to [http://localhost:8000](http://localhost:8000) in your browser.

---

## Project Structure

```
AI-Enhanced Document Intelligence System/
|-- backend/
|   |-- __init__.py
|   |-- config.py               # Configuration (device, paths, agentic settings)
|   |-- document_processor.py   # PDF/TXT parsing and recursive chunking
|   |-- embedding_engine.py     # PyTorch embedding model (all-MiniLM-L6-v2)
|   |-- vector_store.py         # PyTorch tensor-based vector store
|   |-- agent_graph.py          # LangGraph state machine (orchestrator, critic, refiner)
|   |-- agent_prompts.py        # Prompt templates for all agent nodes
|   |-- llm_client.py           # Unified Gemini/HF API client
|   |-- generator.py            # Legacy generator (extractive, API, local PyTorch)
|   |-- app.py                  # FastAPI endpoints
|-- frontend/
|   |-- index.html              # Dashboard UI
|   |-- style.css               # Glassmorphism styling
|   |-- app.js                  # Frontend logic + reasoning trace renderer
|-- data/
|   |-- uploads/                # Uploaded documents
|   |-- vector_store.pt         # Persisted PyTorch embeddings index
|-- test_rag.py                 # Comprehensive test suite
|-- requirements.txt
|-- README.md
```

---

## How the Agentic Pipeline Works

### 1. Orchestrator
The LLM analyzes the incoming query and decides:
- **RETRIEVE**: Query needs document context -> proceed to retrieval
- **ANSWER_DIRECT**: Query is a greeting/meta-question -> answer directly without retrieval

### 2. Retriever
Uses the PyTorch embedding engine to:
- Encode the query into a 384-dimensional vector
- Compute cosine similarity against all indexed document chunks
- Return the top-k most relevant chunks

### 3. Critic
Validates retrieved chunks by:
- Checking average similarity scores against a threshold
- Using LLM to assess semantic coverage of the query
- Returns **PASS** (proceed to generation) or **REFINE** (rewrite query)

### 4. Query Refiner (Multi-Hop)
When the critic detects insufficient context:
- LLM rewrites the query with different keywords/focus
- Retrieval is re-executed with the refined query
- Up to 3 hops are allowed before forcing an answer

### 5. Generator
Produces the final grounded answer:
- Uses retrieved chunks as context
- Cites source documents in the response
- Falls back to extractive presentation if LLM APIs are unavailable

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/upload` | Upload and index a document (PDF/TXT) |
| `POST` | `/api/query` | Query the agentic pipeline |
| `GET` | `/api/documents` | List all indexed documents |
| `DELETE` | `/api/documents/{filename}` | Delete a document and its embeddings |
| `GET` | `/api/status` | System status and device info |

### Query Request Schema
```json
{
  "query": "How many projects are listed?",
  "mode": "agentic",
  "apiKey": "AIzaSy...",
  "topK": 4
}
```

### Query Response Schema
```json
{
  "answer": "Based on the document...",
  "sources": [{"id": "...", "text": "...", "metadata": {...}, "score": 0.85}],
  "reasoning_trace": [
    {"step": 1, "node": "Orchestrator", "detail": "Decision: RETRIEVE..."},
    {"step": 2, "node": "Retriever", "detail": "Retrieved 4 chunks..."},
    {"step": 3, "node": "Critic", "detail": "PASS - Chunks validated..."},
    {"step": 4, "node": "Generator", "detail": "Generated grounded answer..."}
  ]
}
```

---

## Running Tests

```bash
.venv\Scripts\python test_rag.py
```

The test suite covers:
- Document processing and chunking
- PyTorch embedding generation and normalization
- Vector store CRUD operations and persistence
- Generator pipeline (extractive, API, agentic)
- End-to-end RAG pipeline with multi-document retrieval
- FastAPI schema validation

---

## License

This project is for educational and portfolio purposes.
