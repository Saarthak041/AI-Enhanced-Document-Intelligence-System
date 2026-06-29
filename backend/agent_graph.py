"""
LangGraph Agentic RAG Pipeline
================================
Implements a state-graph orchestrator with:
  - Orchestrator Node: Decides whether retrieval is needed
  - Retriever Node: Semantic search via PyTorch vector store
  - Critic Node: Validates retrieved chunk quality
  - Query Refiner Node: Rewrites queries for multi-hop retrieval
  - Generator Node: Produces grounded answers with source citations

The graph supports up to MAX_REASONING_HOPS iterations of the
critic-refine-retrieve loop before forcing a final answer.
"""

from __future__ import annotations
import time
from typing import TypedDict, Literal

from langgraph.graph import StateGraph, END

from backend.config import MAX_REASONING_HOPS, CRITIC_RELEVANCE_THRESHOLD
from backend.embedding_engine import embedding_engine
from backend.vector_store import vector_store
from backend.llm_client import call_llm, LLMError
from backend.agent_prompts import (
    ORCHESTRATOR_SYSTEM, ORCHESTRATOR_PROMPT,
    CRITIC_SYSTEM, CRITIC_PROMPT,
    REFINER_SYSTEM, REFINER_PROMPT,
    GENERATOR_SYSTEM, GENERATOR_PROMPT,
    DIRECT_ANSWER_PROMPT,
)


# ─────────────────────────────────────────────────
# Agent State Definition
# ─────────────────────────────────────────────────

class AgentState(TypedDict):
    """Shared state passed between all graph nodes."""
    # Input
    query: str
    original_query: str
    api_key: str | None
    top_k: int
    
    # Orchestrator
    orchestrator_decision: str  # "RETRIEVE" | "ANSWER_DIRECT"
    
    # Retrieval
    retrieved_chunks: list[dict]
    retrieval_scores: list[float]
    
    # Critic
    critic_verdict: str   # "PASS" | "REFINE"
    critic_feedback: str
    
    # Reasoning control
    hop_count: int
    max_hops: int
    
    # Output
    answer: str
    reasoning_trace: list[dict]  # [{step, node, detail, timestamp}]


# ─────────────────────────────────────────────────
# Helper: Add trace step
# ─────────────────────────────────────────────────

def _add_trace(state: AgentState, node: str, detail: str) -> AgentState:
    """Append a reasoning trace step to the state."""
    trace = list(state.get("reasoning_trace", []))
    trace.append({
        "step": len(trace) + 1,
        "node": node,
        "detail": detail,
        "timestamp": time.time(),
    })
    state["reasoning_trace"] = trace
    return state


# ─────────────────────────────────────────────────
# Node: Orchestrator
# ─────────────────────────────────────────────────

def orchestrator_node(state: AgentState) -> AgentState:
    """
    Analyzes the query and decides whether document retrieval is needed.
    Uses LLM to make the decision.
    """
    query = state["query"]
    
    # Check if we even have documents indexed
    doc_count = len(vector_store.get_documents())
    chunk_count = len(vector_store.chunks)
    
    # If no documents, skip retrieval
    if chunk_count == 0:
        state["orchestrator_decision"] = "ANSWER_DIRECT"
        state = _add_trace(state, "Orchestrator", 
            "No documents indexed. Routing to direct answer.")
        return state
    
    try:
        prompt = ORCHESTRATOR_PROMPT.format(
            query=query,
            doc_count=doc_count,
            chunk_count=chunk_count,
        )
        response = call_llm(
            prompt=prompt,
            api_key=state.get("api_key"),
            temperature=0.0,
            max_tokens=100,
            system_prompt=ORCHESTRATOR_SYSTEM,
        )
        
        # Parse decision from first line
        first_line = response.strip().split("\n")[0].strip().upper()
        
        if "ANSWER_DIRECT" in first_line:
            decision = "ANSWER_DIRECT"
        else:
            decision = "RETRIEVE"
        
        reason = response.strip().split("\n", 1)[-1].strip() if "\n" in response else ""
        state["orchestrator_decision"] = decision
        state = _add_trace(state, "Orchestrator", 
            f"Decision: {decision}. {reason}")
        
    except LLMError:
        # If LLM fails, default to retrieval (safer)
        state["orchestrator_decision"] = "RETRIEVE"
        state = _add_trace(state, "Orchestrator", 
            "LLM unavailable, defaulting to RETRIEVE.")
    
    return state


# ─────────────────────────────────────────────────
# Node: Retriever
# ─────────────────────────────────────────────────

def retriever_node(state: AgentState) -> AgentState:
    """
    Performs semantic search using PyTorch embeddings and cosine similarity.
    Reuses the existing embedding engine and vector store.
    """
    query = state["query"]
    top_k = state.get("top_k", 4)
    hop = state.get("hop_count", 0)
    
    # Compute query embedding
    query_emb = embedding_engine.get_embeddings([query])
    
    # Search vector store
    results = vector_store.search(query_emb, k=top_k)
    
    if hop == 0:
        # First retrieval — store results directly
        state["retrieved_chunks"] = results
    else:
        # Multi-hop — merge with existing chunks, deduplicate by chunk id
        existing = {c["id"]: c for c in state.get("retrieved_chunks", [])}
        for r in results:
            if r["id"] not in existing:
                existing[r["id"]] = r
        # Re-sort by score descending
        merged = sorted(existing.values(), key=lambda x: x["score"], reverse=True)
        state["retrieved_chunks"] = merged[:top_k + 2]  # Keep slightly more for multi-hop
    
    scores = [c["score"] for c in state["retrieved_chunks"]]
    state["retrieval_scores"] = scores
    avg_score = sum(scores) / len(scores) if scores else 0
    
    state = _add_trace(state, "Retriever", 
        f"Retrieved {len(state['retrieved_chunks'])} chunks (avg similarity: {avg_score:.3f}). "
        f"Query: \"{query[:80]}{'...' if len(query) > 80 else ''}\"")
    
    return state


# ─────────────────────────────────────────────────
# Node: Critic
# ─────────────────────────────────────────────────

def critic_node(state: AgentState) -> AgentState:
    """
    Validates the quality of retrieved chunks.
    Checks relevance scores and uses LLM for semantic coverage assessment.
    """
    chunks = state.get("retrieved_chunks", [])
    scores = state.get("retrieval_scores", [])
    hop = state.get("hop_count", 0)
    max_hops = state.get("max_hops", MAX_REASONING_HOPS)
    
    # If we've exhausted hops, force PASS
    if hop >= max_hops - 1:
        state["critic_verdict"] = "PASS"
        state["critic_feedback"] = "Max reasoning hops reached. Proceeding with available context."
        state = _add_trace(state, "Critic", 
            f"PASS (forced) - Max hops ({max_hops}) reached. Using available context.")
        return state
    
    # If no chunks retrieved, force PASS with empty context
    if not chunks:
        state["critic_verdict"] = "PASS"
        state["critic_feedback"] = "No chunks retrieved."
        state = _add_trace(state, "Critic", "PASS - No chunks available.")
        return state
    
    avg_score = sum(scores) / len(scores) if scores else 0
    
    # Quick heuristic check first
    if avg_score < CRITIC_RELEVANCE_THRESHOLD * 0.5:
        # Very low scores — definitely needs refinement
        state["critic_verdict"] = "REFINE"
        state["critic_feedback"] = f"Very low avg similarity ({avg_score:.3f}). Chunks likely irrelevant."
        state = _add_trace(state, "Critic", 
            f"REFINE - Avg similarity {avg_score:.3f} below threshold. Chunks need re-retrieval.")
        state["hop_count"] = hop + 1
        return state
    
    # Use LLM for deeper semantic evaluation
    try:
        chunks_text = "\n\n".join([
            f"[Chunk {i+1} | Source: {c['metadata']['source']} | Score: {c['score']:.3f}]\n{c['text'][:300]}"
            for i, c in enumerate(chunks[:5])
        ])
        
        prompt = CRITIC_PROMPT.format(
            query=state["original_query"],
            chunk_count=len(chunks),
            avg_score=avg_score,
            chunks_text=chunks_text,
            hop_count=hop + 1,
            max_hops=max_hops,
        )
        
        response = call_llm(
            prompt=prompt,
            api_key=state.get("api_key"),
            temperature=0.0,
            max_tokens=200,
            system_prompt=CRITIC_SYSTEM,
        )
        
        first_line = response.strip().split("\n")[0].strip().upper()
        feedback = response.strip().split("\n", 1)[-1].strip() if "\n" in response else ""
        
        if "REFINE" in first_line:
            state["critic_verdict"] = "REFINE"
            state["critic_feedback"] = feedback
            state["hop_count"] = hop + 1
            state = _add_trace(state, "Critic", 
                f"REFINE - {feedback[:150]}")
        else:
            state["critic_verdict"] = "PASS"
            state["critic_feedback"] = feedback
            state = _add_trace(state, "Critic", 
                f"PASS - Chunks validated. {feedback[:100]}")
    
    except LLMError:
        # If LLM fails, use heuristic
        if avg_score >= CRITIC_RELEVANCE_THRESHOLD:
            state["critic_verdict"] = "PASS"
            state["critic_feedback"] = "LLM unavailable, passed on heuristic score."
        else:
            state["critic_verdict"] = "REFINE"
            state["critic_feedback"] = "LLM unavailable, scores below threshold."
            state["hop_count"] = hop + 1
        state = _add_trace(state, "Critic", 
            f"{state['critic_verdict']} (heuristic, LLM unavailable) - avg score {avg_score:.3f}")
    
    return state


# ─────────────────────────────────────────────────
# Node: Query Refiner
# ─────────────────────────────────────────────────

def query_refiner_node(state: AgentState) -> AgentState:
    """
    Rewrites the query to improve the next retrieval attempt.
    Decomposes complex queries or uses different keywords.
    """
    try:
        prompt = REFINER_PROMPT.format(
            original_query=state["original_query"],
            current_query=state["query"],
            critic_feedback=state.get("critic_feedback", "Insufficient context retrieved."),
        )
        
        refined = call_llm(
            prompt=prompt,
            api_key=state.get("api_key"),
            temperature=0.3,
            max_tokens=60,
            system_prompt=REFINER_SYSTEM,
        )
        
        refined = refined.strip().strip('"').strip("'")
        
        if refined and len(refined) > 5:
            state["query"] = refined
            state = _add_trace(state, "Query Refiner", 
                f"Refined query: \"{refined[:100]}\"")
        else:
            state = _add_trace(state, "Query Refiner", 
                "Refinement produced empty result. Keeping original query.")
    
    except LLMError:
        state = _add_trace(state, "Query Refiner", 
            "LLM unavailable. Keeping original query for re-retrieval.")
    
    return state


# ─────────────────────────────────────────────────
# Node: Generator
# ─────────────────────────────────────────────────

def generator_node(state: AgentState) -> AgentState:
    """
    Generates the final grounded answer using the retrieved context.
    Falls back to extractive if LLM is unavailable.
    """
    chunks = state.get("retrieved_chunks", [])
    query = state["original_query"]
    
    if not chunks:
        state["answer"] = (
            "No relevant document passages were found. "
            "Please upload documents and try a more specific query."
        )
        state = _add_trace(state, "Generator", "No context available. Returned guidance message.")
        return state
    
    # Build context string with source attribution
    context = "\n\n".join([
        f"[Source: {c['metadata']['source']}, "
        f"Page: {c['metadata'].get('page', 'N/A')}, "
        f"Similarity: {c['score']:.3f}]\n{c['text']}"
        for c in chunks
    ])
    
    try:
        prompt = GENERATOR_PROMPT.format(
            query=query,
            context=context,
        )
        
        answer = call_llm(
            prompt=prompt,
            api_key=state.get("api_key"),
            temperature=0.2,
            max_tokens=1024,
            system_prompt=GENERATOR_SYSTEM,
        )
        
        state["answer"] = answer
        state = _add_trace(state, "Generator", 
            f"Generated grounded answer ({len(answer)} chars) from {len(chunks)} source chunks.")
    
    except LLMError:
        # Fallback to extractive presentation
        state["answer"] = _extractive_fallback(query, chunks)
        state = _add_trace(state, "Generator", 
            "LLM unavailable. Used extractive fallback to present source passages.")
    
    return state


def direct_answer_node(state: AgentState) -> AgentState:
    """
    Handles queries that don't need retrieval (greetings, meta-questions).
    """
    try:
        prompt = DIRECT_ANSWER_PROMPT.format(query=state["query"])
        answer = call_llm(
            prompt=prompt,
            api_key=state.get("api_key"),
            temperature=0.5,
            max_tokens=300,
        )
        state["answer"] = answer
        state = _add_trace(state, "Direct Answer", "Responded without document retrieval.")
        
    except LLMError:
        state["answer"] = (
            "Hello! I'm DocIntel, an Agentic Document Intelligence System. "
            "Upload documents using the sidebar, then ask me questions and I'll "
            "search through them using multi-hop reasoning to find answers. "
            "Please provide an API key (Gemini or HuggingFace) for the best experience."
        )
        state = _add_trace(state, "Direct Answer", "LLM unavailable, used default greeting.")
    
    return state


# ─────────────────────────────────────────────────
# Extractive Fallback (no LLM needed)
# ─────────────────────────────────────────────────

def _extractive_fallback(query: str, chunks: list[dict]) -> str:
    """Structured presentation of retrieved chunks when LLM is unavailable."""
    parts = ["**Based on retrieved document passages:**\n"]
    
    for i, c in enumerate(chunks):
        score_pct = round(c["score"] * 100)
        source = c["metadata"]["source"]
        page = c["metadata"].get("page")
        loc = f"{source}, Page {page}" if page else source
        
        parts.append(f"**[Source {i+1}: {loc}]** (Relevance: {score_pct}%)")
        text = c["text"][:350] + "..." if len(c["text"]) > 350 else c["text"]
        parts.append(f"> {text}\n")
    
    parts.append(
        "*Note: Answer generated via Extractive Fallback (LLM API unavailable). "
        "Provide an API key for AI-generated answers.*"
    )
    return "\n".join(parts)


# ─────────────────────────────────────────────────
# Graph Edge Routing Functions
# ─────────────────────────────────────────────────

def route_after_orchestrator(state: AgentState) -> str:
    """Route based on orchestrator decision."""
    if state.get("orchestrator_decision") == "ANSWER_DIRECT":
        return "direct_answer"
    return "retriever"


def route_after_critic(state: AgentState) -> str:
    """Route based on critic verdict."""
    if state.get("critic_verdict") == "REFINE":
        return "query_refiner"
    return "generator"


# ─────────────────────────────────────────────────
# Build the LangGraph State Machine
# ─────────────────────────────────────────────────

def build_agent_graph() -> StateGraph:
    """
    Constructs and compiles the agentic RAG state graph.
    
    Flow:
        orchestrator -> [RETRIEVE] -> retriever -> critic -> [PASS] -> generator -> END
                                                          -> [REFINE] -> query_refiner -> retriever (loop)
                     -> [ANSWER_DIRECT] -> direct_answer -> END
    """
    graph = StateGraph(AgentState)
    
    # Add nodes
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("critic", critic_node)
    graph.add_node("query_refiner", query_refiner_node)
    graph.add_node("generator", generator_node)
    graph.add_node("direct_answer", direct_answer_node)
    
    # Set entry point
    graph.set_entry_point("orchestrator")
    
    # Conditional edge from orchestrator
    graph.add_conditional_edges(
        "orchestrator",
        route_after_orchestrator,
        {
            "retriever": "retriever",
            "direct_answer": "direct_answer",
        },
    )
    
    # Retriever always goes to critic
    graph.add_edge("retriever", "critic")
    
    # Conditional edge from critic
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "query_refiner": "query_refiner",
            "generator": "generator",
        },
    )
    
    # Query refiner loops back to retriever
    graph.add_edge("query_refiner", "retriever")
    
    # Terminal nodes
    graph.add_edge("generator", END)
    graph.add_edge("direct_answer", END)
    
    return graph.compile()


# ─────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────

# Compile the graph once at module load
agent_graph = build_agent_graph()


def run_agentic_query(
    query: str,
    api_key: str | None = None,
    top_k: int = 4,
) -> dict:
    """
    Execute the full agentic RAG pipeline.
    
    Args:
        query: The user's question
        api_key: Gemini or HF API key
        top_k: Number of chunks to retrieve per hop
        
    Returns:
        dict with keys: answer, sources, reasoning_trace
    """
    initial_state: AgentState = {
        "query": query,
        "original_query": query,
        "api_key": api_key,
        "top_k": top_k,
        "orchestrator_decision": "",
        "retrieved_chunks": [],
        "retrieval_scores": [],
        "critic_verdict": "",
        "critic_feedback": "",
        "hop_count": 0,
        "max_hops": MAX_REASONING_HOPS,
        "answer": "",
        "reasoning_trace": [],
    }
    
    print(f"[AgentGraph] Starting agentic pipeline for query: \"{query[:80]}\"")
    start_time = time.time()
    
    # Run the graph
    final_state = agent_graph.invoke(initial_state)
    
    elapsed = time.time() - start_time
    print(f"[AgentGraph] Pipeline completed in {elapsed:.2f}s "
          f"({len(final_state.get('reasoning_trace', []))} steps, "
          f"{final_state.get('hop_count', 0)} hops)")
    
    return {
        "answer": final_state.get("answer", "No answer generated."),
        "sources": final_state.get("retrieved_chunks", []),
        "reasoning_trace": final_state.get("reasoning_trace", []),
    }
