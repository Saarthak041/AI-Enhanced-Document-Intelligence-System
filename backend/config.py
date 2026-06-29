import os
import torch

# Base directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
INDEX_PATH = os.path.join(DATA_DIR, "vector_store.pt")

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)

# NLP / PyTorch configuration
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# Chunking settings
DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 120

# PyTorch device configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Config] Using device: {DEVICE} for PyTorch models.")

# ──────────────────────────────────────────────
# Agentic RAG Settings
# ──────────────────────────────────────────────
MAX_REASONING_HOPS = 3           # Max retrieval-critic-refine loops
CRITIC_RELEVANCE_THRESHOLD = 0.35  # Minimum avg cosine sim for chunks to pass critic
CRITIC_COVERAGE_THRESHOLD = 0.5    # Minimum fraction of query terms covered by chunks
DEFAULT_AGENT_MODE = "agentic"     # "agentic" or "simple"
