# HR-RAG – Local-First RAG System for Lecture Slides

Ask natural-language questions about your Human Resources lecture slides and get grounded, cited answers — no cloud, no training, works offline.

```
You:  What is the difference between job description and job specification?

Bot:  According to slides 87–89 (Job Analysis), a job description outlines the
      duties, responsibilities, and working conditions of a role, while a job
      specification lists the qualifications, skills, and experience required
      of the person filling the role…  [sources cited]
```

---

## Architecture

```
PDF(s)
  │
  ▼  [VM – GPU]
ingest.py  →  slide text + tables + diagram notes  →  chunks (~600 tokens)
  │
  ▼
embed.py   →  BAAI/bge-small-en-v1.5 embeddings (384-dim, normalised)
  │
  ▼
build_index.py  →  FAISS IndexFlatIP  →  data/index/
  │
  ▼  [commit + push]
GitHub
  │
  ▼  [laptop – CPU only]
ask.py  →  embed query (CPU)  →  FAISS search  →  cross-encoder rerank
        →  Ollama llama3.1:8b  →  grounded answer + slide citations
```

**Key design choices**

| Choice | Reason |
|---|---|
| `bge-small-en-v1.5` | Best retrieval quality/size ratio; 384-dim → tiny index |
| `IndexFlatIP` | Exact cosine search; trivially fast for ≤ 5 k chunks |
| Embeddings committed to git | Laptop never needs GPU or re-embedding |
| Cross-encoder reranker | Recovers ~15 % more relevant chunks vs embedding-only |
| Ollama (local LLM) | No API keys; `llama3.1:8b` fits in 8 GB RAM |
| Temperature = 0.1 | Factual answers; hallucination is minimised |

---

## Setup

### On the VM (build / indexing)

```bash
# 1. Clone (or init) the repo
cd /path/to/hr_rag

# 2. Install dependencies  (torch is already present on the VM)
pip install pymupdf pdfplumber sentence-transformers faiss-cpu tiktoken ollama rich numpy tqdm

# 3. Drop your PDF(s) into data/pdfs/
cp merged_10.pdf data/pdfs/

# 4. Build the index  (uses GPU automatically if VRAM is free)
python build.py

# 5. Commit the generated files
git add data/processed/ data/index/ src/ build.py ask.py requirements.txt
git commit -m "Add HR-RAG index"
git push
```

### On your laptop (query only)

```bash
# 1. Pull the repo
git clone <your-repo-url>
cd hr_rag

# 2. Install dependencies (CPU-only torch)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install pymupdf pdfplumber sentence-transformers faiss-cpu tiktoken ollama rich numpy tqdm

# 3. Install and start Ollama  →  https://ollama.com
ollama pull llama3.1:8b

# 4. Ask questions
python ask.py                          # interactive REPL
python ask.py "What is HRM planning?"  # single question
```

---

## Usage

### Interactive mode (recommended)
```
python ask.py
```
Commands inside the REPL:
- `verbose` – toggle showing the raw retrieved slide text
- `no-llm`  – retrieval-only mode (useful if Ollama isn't running)
- `quit`    – exit

### Single question
```bash
python ask.py "Explain the recruitment and selection process"
python ask.py --verbose "What are the stages of HRM?"
python ask.py --no-llm  "Performance appraisal methods"   # just retrieval
python ask.py --top-k 7 "Describe training and development"
```

### Options
```
--top-k N        Number of slides to retrieve (default: 5)
--model NAME     Ollama model name (default: llama3.1:8b)
--no-rerank      Skip cross-encoder reranking
--no-llm         Show retrieved slides only (no LLM)
--verbose        Show raw retrieved slide text
--device auto|cpu|cuda
```

---

## Updating PDFs

```bash
# On the VM:
cp new_slides.pdf data/pdfs/
python build.py          # only changed PDFs are re-processed

git add data/processed/ data/index/
git commit -m "Add new slides"
git push

# On laptop:
git pull
python ask.py
```

---

## File structure

```
hr_rag/
├── data/
│   ├── pdfs/                  # your PDFs (git-ignored)
│   ├── processed/
│   │   ├── manifest.json      # checksum registry (incremental updates)
│   │   ├── all_chunks.json    # all text chunks (committed)
│   │   ├── all_embeddings.npy # pre-computed vectors (committed, ~1 MB)
│   │   └── *_chunks.json      # per-PDF chunk cache
│   └── index/
│       ├── faiss.index        # FAISS index (committed, ~1 MB)
│       └── metadata.json      # chunk metadata (committed)
├── src/
│   ├── config.py              # all tuneable parameters
│   ├── ingest.py              # PDF → slides → chunks
│   ├── embed.py               # GPU/CPU embedding
│   ├── build_index.py         # FAISS index builder
│   └── query.py               # RAG engine
├── build.py                   # VM: build index
├── ask.py                     # laptop: Q&A interface
└── requirements.txt
```

---

## Retrieval tips

- **Be specific**: "What are the four stages of the selection process?" retrieves better than "selection"
- **Use course vocabulary**: match the terminology used in the slides
- **Use `--verbose`** to see whether the right slides were retrieved; if not, rephrase
- **Top-k tuning**: `--top-k 7` helps for broad topics spanning many slides
- The reranker adds ~1 s latency but meaningfully improves precision — keep it on
