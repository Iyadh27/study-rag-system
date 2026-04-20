from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).parent.parent
DATA_DIR      = ROOT_DIR / "data"
PDF_DIR       = DATA_DIR / "pdfs"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR     = DATA_DIR / "index"

# ── Embedding model ───────────────────────────────────────────────────────────
# bge-small-en-v1.5: 33M params, 384-dim, excellent retrieval quality/speed
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM   = 384

# ── Cross-encoder reranker (optional, loaded lazily) ─────────────────────────
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── Local LLM via Ollama ──────────────────────────────────────────────────────
OLLAMA_MODEL = "llama3.1:8b"

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 600   # target tokens per chunk
CHUNK_OVERLAP = 80    # overlap tokens (using last slide title as context)

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K        = 5   # final chunks returned to LLM
TOP_K_BEFORE_RERANK = 10  # FAISS retrieves this many, reranker picks TOP_K

# ── GPU ───────────────────────────────────────────────────────────────────────
MIN_VRAM_MB        = 1200  # minimum free VRAM to attempt GPU embedding
EMBED_BATCH_GPU    = 64
EMBED_BATCH_CPU    = 16

# ── Font size heuristics for slide title detection ────────────────────────────
TITLE_SIZE_RATIO   = 1.25   # span size / median_body_size  →  candidate title
FOOTNOTE_MAX_SIZE  = 12     # sizes ≤ this are treated as page-number / footer
TITLE_Y_FRACTION   = 0.30   # top 30 % of page height → title zone
