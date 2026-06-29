import os
import shutil
import torch
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import UPLOADS_DIR, DEVICE
from backend.document_processor import process_document
from backend.embedding_engine import embedding_engine
from backend.vector_store import vector_store
from backend.generator import generate_grounded_response
from backend.agent_graph import run_agentic_query

app = FastAPI(
    title="Agentic Document Intelligence System",
    description="AI-Powered QA over Unstructured Docs with LangGraph Orchestration, "
                "PyTorch Semantic Retrieval, and Multi-Hop Reasoning",
    version="2.0.0"
)

# Enable CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Schemas
class QueryRequest(BaseModel):
    query: str
    mode: str = "agentic"  # "agentic" | "extractive" | "api"
    apiKey: Optional[str] = None
    topK: int = 4

@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    chunkSize: int = Form(600),
    chunkOverlap: int = Form(120)
):
    """
    Upload a document, parse it, chunk it, generate embeddings using PyTorch, and index it.
    """
    filename = file.filename
    if not filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
        
    _, ext = os.path.splitext(filename.lower())
    if ext not in [".pdf", ".txt"]:
        raise HTTPException(status_code=400, detail="Unsupported file format. Please upload PDF or TXT files.")
        
    # Save the file temporarily in UPLOADS_DIR
    dest_path = os.path.join(UPLOADS_DIR, filename)
    try:
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {str(e)}")
        
    # Process and Chunk the file
    try:
        chunks = process_document(dest_path, filename, chunk_size=chunkSize, chunk_overlap=chunkOverlap)
        if not chunks:
            os.remove(dest_path)
            raise HTTPException(status_code=400, detail="Could not extract any valid text from this file.")
            
        # Extract plain texts for the embedding model
        texts_to_embed = [chunk["text"] for chunk in chunks]
        
        # Generate embeddings in PyTorch
        embeddings = embedding_engine.get_embeddings(texts_to_embed)
        
        # Store in PyTorch Vector Store
        vector_store.add_documents(chunks, embeddings)
        
        return {
            "success": True,
            "filename": filename,
            "chunks_count": len(chunks),
            "message": f"Successfully indexed '{filename}' with {len(chunks)} chunks using PyTorch embeddings."
        }
    except Exception as e:
        if os.path.exists(dest_path):
            os.remove(dest_path)
        print(f"[App] Indexing error for {filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Error during document indexing: {str(e)}")

@app.post("/api/query")
async def query_pipeline(request: QueryRequest):
    """
    Perform semantic search and return a grounded response.
    
    Modes:
      - "agentic": Full LangGraph agent with orchestrator, critic-reflect loop, multi-hop reasoning
      - "extractive": Simple RAG with extractive fallback (offline, no LLM)
      - "api": Simple RAG with LLM API generation
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    # ─── Agentic Mode (LangGraph) ───
    if request.mode == "agentic":
        try:
            result = run_agentic_query(
                query=request.query,
                api_key=request.apiKey,
                top_k=request.topK,
            )
            return {
                "answer": result["answer"],
                "sources": result["sources"],
                "reasoning_trace": result["reasoning_trace"],
            }
        except Exception as e:
            print(f"[App] Agentic pipeline error: {e}")
            raise HTTPException(status_code=500, detail=f"Agentic pipeline error: {str(e)}")
    
    # ─── Simple RAG Mode (backward compatible) ───
    if not vector_store.chunks:
        return {
            "answer": "No documents have been indexed yet. Please upload a PDF or TXT document first.",
            "sources": [],
            "reasoning_trace": [],
        }
        
    try:
        # 1. Compute query embedding
        query_emb = embedding_engine.get_embeddings([request.query])
        
        # 2. Retrieve top-k context chunks using PyTorch cosine similarity
        context_chunks = vector_store.search(query_emb, k=request.topK)
        
        if not context_chunks:
            return {
                "answer": "No relevant document passages could be found.",
                "sources": [],
                "reasoning_trace": [],
            }
            
        # 3. Generate grounded answer
        answer = generate_grounded_response(
            query=request.query,
            context_chunks=context_chunks,
            mode=request.mode,
            api_key=request.apiKey
        )
        
        return {
            "answer": answer,
            "sources": context_chunks,
            "reasoning_trace": [{
                "step": 1, "node": "Simple RAG",
                "detail": f"Retrieved {len(context_chunks)} chunks and generated answer via {request.mode} mode.",
            }],
        }
    except Exception as e:
        print(f"[App] Query pipeline error: {e}")
        raise HTTPException(status_code=500, detail=f"Error running semantic Q&A: {str(e)}")

@app.get("/api/documents")
async def get_documents():
    """Retrieve list of all uploaded documents."""
    return vector_store.get_documents()

@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    """Delete a document and its embeddings from the system."""
    deleted = vector_store.delete_document(filename)
    
    filepath = os.path.join(UPLOADS_DIR, filename)
    if os.path.exists(filepath):
        try:
            os.remove(filepath)
        except Exception as e:
            print(f"[App] Warning: Failed to delete raw file {filepath}: {e}")
            
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found in vector store index.")
        
    return {
        "success": True,
        "message": f"Successfully deleted document '{filename}' and all its corresponding embeddings."
    }

@app.get("/api/status")
async def get_status():
    """System status info."""
    return {
        "device": DEVICE,
        "total_chunks": len(vector_store.chunks),
        "total_documents": len(vector_store.get_documents()),
        "embedding_model": embedding_engine.model.__class__.__name__ if embedding_engine.model else "sentence-transformers/all-MiniLM-L6-v2 (not loaded)",
        "cuda_available": torch.cuda.is_available(),
        "agent_mode": "agentic",
        "max_reasoning_hops": 3,
    }

# Mount static files under frontend/ to root URL
frontend_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
os.makedirs(frontend_path, exist_ok=True)
app.mount("/", StaticFiles(directory=frontend_path, html=True), name="static")
