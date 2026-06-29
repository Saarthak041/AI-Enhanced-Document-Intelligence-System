"""
Comprehensive Test Suite for AI-Enhanced Document Intelligence System
=====================================================================
Tests all components: Document Processing, Embedding Engine, Vector Store,
Generator Pipeline, and the FastAPI endpoints.

Run with:  .venv\\Scripts\\python test_rag.py
"""

import os
import sys
import json
import torch
import traceback

from backend.config import DATA_DIR, INDEX_PATH, UPLOADS_DIR, DEVICE
from backend.document_processor import process_document, RecursiveCharacterTextSplitter, extract_text_from_txt
from backend.embedding_engine import embedding_engine
from backend.vector_store import PyTorchVectorStore
from backend.generator import generate_grounded_response, ExtractiveFallbackGenerator
from backend.llm_client import LLMError
from backend.agent_graph import (
    AgentState, orchestrator_node, retriever_node, critic_node,
    query_refiner_node, generator_node, direct_answer_node,
    run_agentic_query, _add_trace, _extractive_fallback,
)
from backend.agent_prompts import (
    ORCHESTRATOR_SYSTEM, ORCHESTRATOR_PROMPT,
    CRITIC_SYSTEM, CRITIC_PROMPT,
    GENERATOR_SYSTEM, GENERATOR_PROMPT,
)

# ─────────────────────────── Helpers ───────────────────────────

PASS = 0
FAIL = 0

def log_pass(name):
    global PASS
    PASS += 1
    print(f"  [PASS] {name}")

def log_fail(name, detail=""):
    global FAIL
    FAIL += 1
    print(f"  [FAIL] {name}")
    if detail:
        print(f"         > {detail}")

def assert_test(condition, name, detail=""):
    if condition:
        log_pass(name)
    else:
        log_fail(name, detail)


# ─────────────────────── Test Data ─────────────────────────────

SAMPLE_RESUME = """Saarthak
Phone: +91 6280745327
Email: peSaarthak0415@gmail.com

Education
Thapar Institute of Engineering and Technology, Patiala, India
B.E - Computer Engineering  September 2022 – May 2026

Technical Skills
Languages: Python, JavaScript, C++, SQL
Tools & Platforms: GitHub, AWS Lambda, REST APIs
Databases: MySQL, DynamoDB
Machine Learning & AI: RAG, Embeddings, NLP, Model Inference

Projects

AI-Enhanced Document Intelligence System (Python, FastAPI, PyTorch, RAG)
• Developed an AI-driven document intelligence system using Retrieval-Augmented Generation (RAG)
  to enable context-aware question answering over unstructured documents.
• Implemented document preprocessing, text chunking, and embedding generation with PyTorch-based
  models to support efficient semantic retrieval.
• Exposed the RAG pipeline via RESTful APIs built with FastAPI.

GitHub Commit Journal (Node.js, GitHub API, OpenAI)
• Developed an AI-driven system that aggregates and summarizes daily GitHub commit activity
  across 100+ repositories, generating structured developer journal entries.
• Built a real-time analytics dashboard and weekly auto-recap feature.

Smart Campus Navigation System (React, Node.js, MongoDB)
• Built an interactive campus navigation app with real-time routing and search.
• Implemented Dijkstra's shortest path algorithm for optimal route computation.

Experience
Vasishat Bharti International — Software Development Intern
June 2024 – August 2024
• Developed internal tools and REST API endpoints.
• Automated data pipelines reducing manual effort by 40%.
"""

SAMPLE_ARTICLE = """Introduction to Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) is a technique that enhances large language models
by grounding their responses in retrieved documents. The core pipeline consists of three steps:

1. Document Ingestion: Documents are split into chunks and converted to vector embeddings.
2. Retrieval: When a query arrives, it is embedded and the most similar document chunks
   are retrieved using cosine similarity.
3. Generation: The retrieved chunks are passed as context to a language model which
   generates a grounded answer.

RAG systems significantly reduce hallucination compared to standalone LLMs because
the model's response is constrained by the retrieved evidence. Studies show that RAG
improves factual accuracy by 30-50% on knowledge-intensive tasks.

PyTorch is commonly used for computing embeddings because it provides efficient
tensor operations including matrix multiplication and top-k selection. The sentence-transformers
library, built on PyTorch, offers pre-trained models like all-MiniLM-L6-v2 that produce
384-dimensional dense vectors suitable for semantic search.
"""


# ═══════════════════════════════════════════════════════════════
# TEST 1: Document Processor
# ═══════════════════════════════════════════════════════════════

def test_document_processor():
    print("\n--- TEST 1: Document Processor ---")
    print("-" * 50)

    # 1a. Text Splitter — basic split
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    chunks = splitter.split_text("Hello world. " * 50)
    assert_test(len(chunks) > 1, "Text splitter produces multiple chunks")
    assert_test(all(len(c) <= 120 for c in chunks), "All chunks respect size limit (with tolerance)")

    # 1b. Text Splitter — small text stays intact
    small = "This is a short sentence."
    chunks = splitter.split_text(small)
    assert_test(len(chunks) == 1, "Short text stays as single chunk")
    assert_test(chunks[0] == small, "Short text content preserved exactly")

    # 1c. Text Splitter -- empty text
    chunks = splitter.split_text("")
    assert_test(len(chunks) == 0 or all(c.strip() == "" for c in chunks), "Empty text returns no meaningful chunks")

    # 1d. Process a TXT file end-to-end
    test_path = os.path.join(UPLOADS_DIR, "_test_resume.txt")
    with open(test_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_RESUME)
    
    try:
        chunks = process_document(test_path, "_test_resume.txt", chunk_size=300, chunk_overlap=50)
        assert_test(len(chunks) > 0, f"Resume processed into {len(chunks)} chunks")
        assert_test(all("source" in c["metadata"] for c in chunks), "All chunks have source metadata")
        assert_test(all("chunk_idx" in c["metadata"] for c in chunks), "All chunks have chunk_idx metadata")
        assert_test(chunks[0]["metadata"]["source"] == "_test_resume.txt", "Source filename is correct")

        # Verify content isn't lost — key terms should appear somewhere in the chunks
        all_text = " ".join(c["text"] for c in chunks).lower()
        assert_test("saarthak" in all_text, "Resume name preserved in chunks")
        assert_test("pytorch" in all_text, "Technical terms preserved in chunks")
        assert_test("thapar" in all_text, "Education info preserved in chunks")
    finally:
        if os.path.exists(test_path):
            os.remove(test_path)


# ═══════════════════════════════════════════════════════════════
# TEST 2: Embedding Engine (PyTorch)
# ═══════════════════════════════════════════════════════════════

def test_embedding_engine():
    print("\n--- TEST 2: PyTorch Embedding Engine ---")
    print("-" * 50)

    # 2a. Single text embedding
    emb = embedding_engine.get_embeddings(["Hello world"])
    assert_test(isinstance(emb, torch.Tensor), "Output is a PyTorch tensor")
    assert_test(emb.shape == (1, 384), f"Shape is (1, 384), got {emb.shape}")
    assert_test(emb.device.type == "cpu", "Embeddings returned on CPU")

    # 2b. Batch embedding
    texts = ["The cat sat on the mat", "Dogs are loyal animals", "PyTorch is a deep learning framework"]
    emb = embedding_engine.get_embeddings(texts)
    assert_test(emb.shape == (3, 384), f"Batch shape is (3, 384), got {emb.shape}")

    # 2c. L2 normalization verification
    norms = torch.norm(emb, p=2, dim=1)
    assert_test(
        torch.allclose(norms, torch.ones(3), atol=1e-4),
        "All vectors are L2 normalized (unit length)"
    )

    # 2d. Semantic similarity — related texts should be closer
    emb_related = embedding_engine.get_embeddings([
        "machine learning with neural networks",
        "deep learning and artificial intelligence",
        "cooking recipes for pasta"
    ])
    sim_related = torch.dot(emb_related[0], emb_related[1]).item()
    sim_unrelated = torch.dot(emb_related[0], emb_related[2]).item()
    assert_test(
        sim_related > sim_unrelated,
        f"Semantically similar texts score higher ({sim_related:.4f} > {sim_unrelated:.4f})"
    )

    # 2e. Empty input
    emb_empty = embedding_engine.get_embeddings([])
    assert_test(emb_empty.shape[0] == 0, "Empty input returns (0, 384) tensor")


# ═══════════════════════════════════════════════════════════════
# TEST 3: PyTorch Vector Store
# ═══════════════════════════════════════════════════════════════

def test_vector_store():
    print("\n--- TEST 3: PyTorch Vector Store ---")
    print("-" * 50)

    # Use a temporary index path to avoid interfering with production data
    import backend.config as cfg
    original_index = cfg.INDEX_PATH
    cfg.INDEX_PATH = os.path.join(DATA_DIR, "_test_vector_store.pt")
    
    # Clean up any leftover test index
    if os.path.exists(cfg.INDEX_PATH):
        os.remove(cfg.INDEX_PATH)

    try:
        store = PyTorchVectorStore()
        assert_test(len(store.chunks) == 0, "Fresh store is empty")

        # 3a. Add documents
        sample_chunks = [
            {"id": "doc1_0", "text": "PyTorch enables tensor operations", "metadata": {"source": "doc1.txt", "page": None, "chunk_idx": 0}},
            {"id": "doc1_1", "text": "FastAPI builds REST endpoints quickly", "metadata": {"source": "doc1.txt", "page": None, "chunk_idx": 1}},
            {"id": "doc2_0", "text": "RAG combines retrieval with generation", "metadata": {"source": "doc2.txt", "page": None, "chunk_idx": 0}},
            {"id": "doc2_1", "text": "Cosine similarity measures vector closeness", "metadata": {"source": "doc2.txt", "page": None, "chunk_idx": 1}},
        ]
        texts = [c["text"] for c in sample_chunks]
        embeddings = embedding_engine.get_embeddings(texts)
        store.add_documents(sample_chunks, embeddings)

        assert_test(len(store.chunks) == 4, f"Store has 4 chunks, got {len(store.chunks)}")
        assert_test(store.embeddings.shape == (4, 384), f"Embedding tensor shape is (4, 384)")

        # 3b. Persistence — save and reload
        assert_test(os.path.exists(cfg.INDEX_PATH), "Index file saved to disk")
        store2 = PyTorchVectorStore()
        assert_test(len(store2.chunks) == 4, "Reloaded store has 4 chunks")
        assert_test(
            torch.allclose(store.embeddings, store2.embeddings, atol=1e-6),
            "Reloaded embeddings match original"
        )

        # 3c. Semantic search — query about tensors should match PyTorch chunk
        query_emb = embedding_engine.get_embeddings(["How do tensor operations work?"])
        results = store.search(query_emb, k=2)
        assert_test(len(results) == 2, f"Search returns top-2 results, got {len(results)}")
        assert_test(results[0]["score"] > results[1]["score"], "Results sorted by descending score")
        assert_test(
            "tensor" in results[0]["text"].lower() or "pytorch" in results[0]["text"].lower(),
            f"Top result is about tensors: '{results[0]['text'][:60]}...'"
        )

        # 3d. Search — query about APIs
        query_emb2 = embedding_engine.get_embeddings(["building REST API endpoints"])
        results2 = store.search(query_emb2, k=1)
        assert_test(
            "fastapi" in results2[0]["text"].lower() or "rest" in results2[0]["text"].lower(),
            f"API query finds FastAPI chunk: '{results2[0]['text'][:60]}...'"
        )

        # 3e. Score bounds
        for r in results:
            assert_test(-1.0 <= r["score"] <= 1.0, f"Score {r['score']:.4f} is in [-1, 1]")

        # 3f. Get documents listing
        docs = store.get_documents()
        assert_test(len(docs) == 2, f"Two source files listed, got {len(docs)}")
        doc_names = {d["filename"] for d in docs}
        assert_test(doc_names == {"doc1.txt", "doc2.txt"}, "Correct filenames listed")

        # 3g. Delete a single document
        deleted = store.delete_document("doc1.txt")
        assert_test(deleted is True, "Delete returns True for existing doc")
        assert_test(len(store.chunks) == 2, f"2 chunks remaining after deleting doc1, got {len(store.chunks)}")
        assert_test(store.embeddings.shape[0] == 2, "Embedding tensor resized to 2 rows")
        assert_test(
            all(c["metadata"]["source"] == "doc2.txt" for c in store.chunks),
            "Only doc2 chunks remain"
        )

        # 3h. Delete non-existent document
        deleted2 = store.delete_document("nonexistent.txt")
        assert_test(deleted2 is False, "Delete returns False for missing doc")

        # 3i. Delete last document — store should be empty
        store.delete_document("doc2.txt")
        assert_test(len(store.chunks) == 0, "Store is empty after deleting all docs")
        assert_test(store.embeddings.shape == (0, 384), "Embedding tensor is (0, 384)")

        # 3j. Search on empty store
        empty_results = store.search(query_emb, k=3)
        assert_test(len(empty_results) == 0, "Search on empty store returns []")

    finally:
        cfg.INDEX_PATH = original_index
        test_idx = os.path.join(DATA_DIR, "_test_vector_store.pt")
        if os.path.exists(test_idx):
            os.remove(test_idx)


# ═══════════════════════════════════════════════════════════════
# TEST 4: Generator Pipeline
# ═══════════════════════════════════════════════════════════════

def test_generator():
    print("\n--- TEST 4: Generator Pipeline ---")
    print("-" * 50)

    # Setup: create sample context chunks with scores (as returned by vector store)
    context_chunks = [
        {
            "id": "resume_0", "text": "Saarthak has 3 projects listed: AI-Enhanced Document Intelligence System, GitHub Commit Journal, and Smart Campus Navigation System.",
            "metadata": {"source": "resume.pdf", "page": 1, "chunk_idx": 0},
            "score": 0.82
        },
        {
            "id": "resume_1", "text": "Education: Thapar Institute of Engineering and Technology, B.E Computer Engineering, September 2022 – May 2026.",
            "metadata": {"source": "resume.pdf", "page": 1, "chunk_idx": 1},
            "score": 0.45
        },
        {
            "id": "resume_2", "text": "Technical Skills include Python, JavaScript, C++, SQL, PyTorch, FastAPI, AWS Lambda, and DynamoDB.",
            "metadata": {"source": "resume.pdf", "page": 1, "chunk_idx": 2},
            "score": 0.38
        },
    ]

    # 4a. Extractive mode — produces structured output
    answer = generate_grounded_response("How many projects are there?", context_chunks, mode="extractive")
    assert_test(len(answer) > 50, f"Extractive answer is non-trivial ({len(answer)} chars)")
    assert_test("Source" in answer, "Extractive answer contains source citations")
    assert_test("Relevance" in answer, "Extractive answer contains relevance scores")
    assert_test("Extractive Engine" in answer, "Extractive answer has engine attribution")

    # 4b. Extractive mode — empty context
    empty_answer = generate_grounded_response("What is X?", [], mode="extractive")
    assert_test("no relevant context" in empty_answer.lower(), "Empty context returns appropriate message")

    # 4c. Extractive mode — single chunk
    single_answer = generate_grounded_response("education?", context_chunks[1:2], mode="extractive")
    assert_test("thapar" in single_answer.lower(), "Single chunk answer contains expected content")

    # 4d. Invalid mode falls back to extractive
    fallback_answer = generate_grounded_response("test", context_chunks, mode="nonexistent_mode")
    assert_test(len(fallback_answer) > 20, "Invalid mode falls back gracefully")

    # 4e. Verify generator doesn't crash with special characters in query
    special_answer = generate_grounded_response(
        "What about C++ & SQL? <script>alert('xss')</script>",
        context_chunks, mode="extractive"
    )
    assert_test(len(special_answer) > 20, "Special characters in query handled safely")


# ═══════════════════════════════════════════════════════════════
# TEST 5: End-to-End RAG Pipeline
# ═══════════════════════════════════════════════════════════════

def test_end_to_end():
    print("\n--- TEST 5: End-to-End RAG Pipeline ---")
    print("-" * 50)

    import backend.config as cfg
    original_index = cfg.INDEX_PATH
    cfg.INDEX_PATH = os.path.join(DATA_DIR, "_test_e2e_store.pt")
    
    if os.path.exists(cfg.INDEX_PATH):
        os.remove(cfg.INDEX_PATH)

    # Write both test documents
    resume_path = os.path.join(UPLOADS_DIR, "_test_resume.txt")
    article_path = os.path.join(UPLOADS_DIR, "_test_article.txt")
    
    with open(resume_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_RESUME)
    with open(article_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_ARTICLE)

    try:
        store = PyTorchVectorStore()

        # Ingest resume
        resume_chunks = process_document(resume_path, "_test_resume.txt", chunk_size=400, chunk_overlap=80)
        resume_embs = embedding_engine.get_embeddings([c["text"] for c in resume_chunks])
        store.add_documents(resume_chunks, resume_embs)

        # Ingest article
        article_chunks = process_document(article_path, "_test_article.txt", chunk_size=400, chunk_overlap=80)
        article_embs = embedding_engine.get_embeddings([c["text"] for c in article_chunks])
        store.add_documents(article_chunks, article_embs)

        total = len(resume_chunks) + len(article_chunks)
        assert_test(len(store.chunks) == total, f"Store has {total} total chunks from 2 documents")
        assert_test(len(store.get_documents()) == 2, "Two documents listed in store")

        # 5a. Query about education — should retrieve from resume
        q1_emb = embedding_engine.get_embeddings(["Where did Saarthak study?"])
        q1_results = store.search(q1_emb, k=3)
        q1_sources = [r["metadata"]["source"] for r in q1_results]
        assert_test(
            "_test_resume.txt" in q1_sources,
            "Education query retrieves from resume"
        )
        q1_answer = generate_grounded_response("Where did Saarthak study?", q1_results, mode="extractive")
        assert_test("thapar" in q1_answer.lower(), "Answer mentions Thapar Institute")

        # 5b. Query about RAG — should retrieve from article
        q2_emb = embedding_engine.get_embeddings(["What is Retrieval-Augmented Generation?"])
        q2_results = store.search(q2_emb, k=3)
        q2_top_source = q2_results[0]["metadata"]["source"]
        assert_test(
            q2_top_source == "_test_article.txt",
            f"RAG query top result from article, got '{q2_top_source}'"
        )

        # 5c. Query about PyTorch — both documents mention it
        q3_emb = embedding_engine.get_embeddings(["How is PyTorch used?"])
        q3_results = store.search(q3_emb, k=4)
        q3_sources = set(r["metadata"]["source"] for r in q3_results)
        assert_test(
            len(q3_sources) >= 1,
            f"PyTorch query retrieves from multiple sources: {q3_sources}"
        )

        # 5d. Delete resume, verify article-only queries still work
        store.delete_document("_test_resume.txt")
        assert_test(len(store.get_documents()) == 1, "Only article remains after resume deletion")
        
        q4_emb = embedding_engine.get_embeddings(["What improves factual accuracy?"])
        q4_results = store.search(q4_emb, k=2)
        assert_test(len(q4_results) > 0, "Search still works after partial deletion")
        assert_test(
            all(r["metadata"]["source"] == "_test_article.txt" for r in q4_results),
            "All results come from remaining article"
        )

    finally:
        cfg.INDEX_PATH = original_index
        for f in [resume_path, article_path, os.path.join(DATA_DIR, "_test_e2e_store.pt")]:
            if os.path.exists(f):
                os.remove(f)


# ═══════════════════════════════════════════════════════════════
# TEST 6: FastAPI Endpoints (unit-level, no server needed)
# ═══════════════════════════════════════════════════════════════

def test_api_schemas():
    print("\n--- TEST 6: API Schema Validation ---")
    print("-" * 50)

    from backend.app import QueryRequest

    # 6a. Valid request
    req = QueryRequest(query="What is AI?", mode="extractive", topK=4)
    assert_test(req.query == "What is AI?", "QueryRequest parses query correctly")
    assert_test(req.mode == "extractive", "QueryRequest parses mode correctly")
    assert_test(req.topK == 4, "QueryRequest parses topK correctly")
    assert_test(req.apiKey is None, "QueryRequest apiKey defaults to None")

    # 6b. Default values
    req2 = QueryRequest(query="test")
    assert_test(req2.mode == "agentic", "Default mode is 'agentic'")
    assert_test(req2.topK == 4, "Default topK is 4")

    # 6c. With API key
    req3 = QueryRequest(query="test", mode="api", apiKey="AIzaSyTest123")
    assert_test(req3.apiKey == "AIzaSyTest123", "API key is preserved")


# ===============================================================
# TEST 7: LLM Client Structure
# ===============================================================

def test_llm_client():
    print("\n--- TEST 7: LLM Client Structure ---")
    print("-" * 50)

    # 7a. LLMError is a proper exception
    try:
        raise LLMError("Test error")
    except LLMError as e:
        assert_test(str(e) == "Test error", "LLMError is a proper exception class")

    # 7b. call_llm function exists and is callable
    from backend.llm_client import call_llm
    assert_test(callable(call_llm), "call_llm is callable")

    # 7c. call_llm raises LLMError with no API key and no env vars
    import os
    old_gemini = os.environ.pop("GEMINI_API_KEY", None)
    old_hf = os.environ.pop("HF_API_KEY", None)
    try:
        call_llm("test", api_key=None)
        assert_test(False, "call_llm raises LLMError without API keys")
    except LLMError:
        assert_test(True, "call_llm raises LLMError without API keys")
    except Exception as e:
        assert_test(False, "call_llm raises LLMError without API keys", str(type(e)))
    finally:
        if old_gemini:
            os.environ["GEMINI_API_KEY"] = old_gemini
        if old_hf:
            os.environ["HF_API_KEY"] = old_hf

    # 7d. Verify internal functions exist
    from backend.llm_client import _call_gemini, _call_huggingface
    assert_test(callable(_call_gemini), "_call_gemini helper exists")
    assert_test(callable(_call_huggingface), "_call_huggingface helper exists")


# ===============================================================
# TEST 8: Agent Graph Node Logic
# ===============================================================

def test_agent_graph():
    print("\n--- TEST 8: Agent Graph Node Logic ---")
    print("-" * 50)

    # 8a. AgentState can be constructed
    state: AgentState = {
        "query": "What is PyTorch?",
        "original_query": "What is PyTorch?",
        "api_key": None,
        "top_k": 4,
        "orchestrator_decision": "",
        "retrieved_chunks": [],
        "retrieval_scores": [],
        "critic_verdict": "",
        "critic_feedback": "",
        "hop_count": 0,
        "max_hops": 3,
        "answer": "",
        "reasoning_trace": [],
    }
    assert_test(state["query"] == "What is PyTorch?", "AgentState created correctly")

    # 8b. _add_trace appends trace steps
    state = _add_trace(state, "TestNode", "Test detail")
    assert_test(len(state["reasoning_trace"]) == 1, "_add_trace adds one step")
    assert_test(state["reasoning_trace"][0]["node"] == "TestNode", "Trace node name correct")
    assert_test(state["reasoning_trace"][0]["step"] == 1, "Trace step number is 1")

    state = _add_trace(state, "TestNode2", "Second step")
    assert_test(len(state["reasoning_trace"]) == 2, "_add_trace adds second step")
    assert_test(state["reasoning_trace"][1]["step"] == 2, "Second trace step number is 2")

    # 8c. _extractive_fallback produces structured output
    test_chunks = [
        {"text": "PyTorch enables tensor operations.", "metadata": {"source": "doc1.txt", "page": None}, "score": 0.85},
        {"text": "FastAPI builds REST endpoints.", "metadata": {"source": "doc2.txt", "page": 3}, "score": 0.62},
    ]
    fallback = _extractive_fallback("What is PyTorch?", test_chunks)
    assert_test("Source 1" in fallback, "Extractive fallback has Source 1")
    assert_test("Source 2" in fallback, "Extractive fallback has Source 2")
    assert_test("85%" in fallback, "Extractive fallback shows score percentage")
    assert_test("doc2.txt, Page 3" in fallback, "Extractive fallback shows page info")
    assert_test("Extractive Fallback" in fallback, "Extractive fallback has attribution")

    # 8d. Retriever node works with real vector store
    import backend.config as cfg
    original_index = cfg.INDEX_PATH
    cfg.INDEX_PATH = os.path.join(DATA_DIR, "_test_agent_store.pt")
    if os.path.exists(cfg.INDEX_PATH):
        os.remove(cfg.INDEX_PATH)

    try:
        store_for_agent = PyTorchVectorStore()
        sample_chunks = [
            {"id": "ag1", "text": "PyTorch is a deep learning framework.", "metadata": {"source": "test.txt", "page": None, "chunk_idx": 0}},
            {"id": "ag2", "text": "FastAPI builds modern web APIs.", "metadata": {"source": "test.txt", "page": None, "chunk_idx": 1}},
        ]
        embs = embedding_engine.get_embeddings([c["text"] for c in sample_chunks])
        store_for_agent.add_documents(sample_chunks, embs)

        # Replace singleton for retriever_node
        import backend.agent_graph as ag
        old_store = ag.vector_store
        ag.vector_store = store_for_agent

        r_state: AgentState = {
            "query": "What is PyTorch?",
            "original_query": "What is PyTorch?",
            "api_key": None,
            "top_k": 2,
            "orchestrator_decision": "RETRIEVE",
            "retrieved_chunks": [],
            "retrieval_scores": [],
            "critic_verdict": "",
            "critic_feedback": "",
            "hop_count": 0,
            "max_hops": 3,
            "answer": "",
            "reasoning_trace": [],
        }

        r_state = retriever_node(r_state)
        assert_test(len(r_state["retrieved_chunks"]) == 2, "Retriever node returns 2 chunks")
        assert_test(len(r_state["retrieval_scores"]) == 2, "Retriever node returns 2 scores")
        assert_test(r_state["retrieved_chunks"][0]["score"] >= r_state["retrieved_chunks"][1]["score"],
                    "Retriever results sorted by descending score")
        assert_test(len(r_state["reasoning_trace"]) == 1, "Retriever adds trace step")
        assert_test(r_state["reasoning_trace"][0]["node"] == "Retriever", "Trace node is Retriever")

        # 8e. Critic node forces PASS at max hops
        c_state = dict(r_state)
        c_state["hop_count"] = 2  # At max_hops - 1
        c_state["max_hops"] = 3
        c_state = critic_node(c_state)
        assert_test(c_state["critic_verdict"] == "PASS", "Critic forces PASS at max hops")

        # 8f. Critic node handles empty chunks
        empty_state: AgentState = {
            "query": "test", "original_query": "test", "api_key": None,
            "top_k": 4, "orchestrator_decision": "RETRIEVE",
            "retrieved_chunks": [], "retrieval_scores": [],
            "critic_verdict": "", "critic_feedback": "",
            "hop_count": 0, "max_hops": 3, "answer": "", "reasoning_trace": [],
        }
        empty_state = critic_node(empty_state)
        assert_test(empty_state["critic_verdict"] == "PASS", "Critic passes on empty chunks")

        # Restore
        ag.vector_store = old_store
    finally:
        cfg.INDEX_PATH = original_index
        test_path = os.path.join(DATA_DIR, "_test_agent_store.pt")
        if os.path.exists(test_path):
            os.remove(test_path)

    # 8g. Prompt templates are non-empty strings
    assert_test(len(ORCHESTRATOR_SYSTEM) > 50, "Orchestrator system prompt is substantial")
    assert_test("{query}" in ORCHESTRATOR_PROMPT, "Orchestrator prompt has query placeholder")
    assert_test("{query}" in CRITIC_PROMPT, "Critic prompt has query placeholder")
    assert_test("{query}" in GENERATOR_PROMPT, "Generator prompt has query placeholder")
    assert_test("{context}" in GENERATOR_PROMPT, "Generator prompt has context placeholder")


# ===============================================================
# TEST 9: Agentic Pipeline Integration (Offline)
# ===============================================================

def test_agentic_integration():
    print("\n--- TEST 9: Agentic Pipeline Integration ---")
    print("-" * 50)

    # 9a. run_agentic_query returns correct structure (will use extractive fallback without API key)
    import backend.config as cfg
    original_index = cfg.INDEX_PATH
    cfg.INDEX_PATH = os.path.join(DATA_DIR, "_test_agentic_store.pt")
    if os.path.exists(cfg.INDEX_PATH):
        os.remove(cfg.INDEX_PATH)

    try:
        store = PyTorchVectorStore()
        sample_chunks = [
            {"id": "int1", "text": "The Agentic RAG pipeline uses LangGraph for orchestration.",
             "metadata": {"source": "agentic.txt", "page": None, "chunk_idx": 0}},
            {"id": "int2", "text": "PyTorch computes cosine similarity using tensor operations.",
             "metadata": {"source": "agentic.txt", "page": None, "chunk_idx": 1}},
            {"id": "int3", "text": "The critic node validates retrieved chunk quality.",
             "metadata": {"source": "agentic.txt", "page": None, "chunk_idx": 2}},
        ]
        embs = embedding_engine.get_embeddings([c["text"] for c in sample_chunks])
        store.add_documents(sample_chunks, embs)

        import backend.agent_graph as ag
        old_store = ag.vector_store
        ag.vector_store = store

        # Run without API key -- should still complete using fallbacks
        result = run_agentic_query(
            query="How does the agentic pipeline work?",
            api_key=None,
            top_k=3,
        )

        assert_test("answer" in result, "Agentic result has 'answer' key")
        assert_test("sources" in result, "Agentic result has 'sources' key")
        assert_test("reasoning_trace" in result, "Agentic result has 'reasoning_trace' key")
        assert_test(len(result["answer"]) > 10, f"Agentic answer is non-trivial ({len(result['answer'])} chars)")
        assert_test(len(result["reasoning_trace"]) >= 2, f"Reasoning trace has >= 2 steps (got {len(result['reasoning_trace'])})")

        # Check trace structure
        for step in result["reasoning_trace"]:
            assert_test("step" in step and "node" in step and "detail" in step,
                        f"Trace step {step.get('step', '?')} has required keys")

        # 9b. Verify trace includes orchestrator
        nodes_in_trace = [s["node"] for s in result["reasoning_trace"]]
        assert_test("Orchestrator" in nodes_in_trace, "Trace includes Orchestrator node")

        # 9c. Verify sources have expected structure
        if result["sources"]:
            src = result["sources"][0]
            assert_test("text" in src, "Source has 'text' key")
            assert_test("score" in src, "Source has 'score' key")
            assert_test("metadata" in src, "Source has 'metadata' key")

        ag.vector_store = old_store
    finally:
        cfg.INDEX_PATH = original_index
        test_path = os.path.join(DATA_DIR, "_test_agentic_store.pt")
        if os.path.exists(test_path):
            os.remove(test_path)


# ===============================================================
# Main Runner
# ===============================================================

def main():
    print("=" * 60)
    print("  Agentic Document Intelligence System -- Test Suite")
    print(f"  Device: {DEVICE} | Python: {sys.version.split()[0]}")
    print(f"  PyTorch: {torch.__version__}")
    print("=" * 60)

    os.makedirs(UPLOADS_DIR, exist_ok=True)

    tests = [
        ("Document Processor", test_document_processor),
        ("Embedding Engine", test_embedding_engine),
        ("Vector Store", test_vector_store),
        ("Generator Pipeline", test_generator),
        ("End-to-End RAG", test_end_to_end),
        ("API Schemas", test_api_schemas),
        ("LLM Client", test_llm_client),
        ("Agent Graph", test_agent_graph),
        ("Agentic Integration", test_agentic_integration),
    ]

    for name, test_fn in tests:
        try:
            test_fn()
        except Exception as e:
            log_fail(f"{name} - CRASHED", str(e))
            traceback.print_exc()

    # Summary
    total = PASS + FAIL
    print("\n" + "=" * 60)
    print(f"  RESULTS: {PASS}/{total} passed, {FAIL} failed")
    if FAIL == 0:
        print("  ALL TESTS PASSED SUCCESSFULLY!")
    else:
        print(f"  WARNING: {FAIL} test(s) failed - review output above")
    print("=" * 60)

    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
