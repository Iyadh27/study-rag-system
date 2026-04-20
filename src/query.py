"""
query.py – RAG retrieval and answer generation.

Pipeline
--------
1. Embed the user query with bge-small (CPU on laptop, GPU if available).
2. FAISS inner-product search → top TOP_K_BEFORE_RERANK candidates.
3. Optional cross-encoder reranking → keep TOP_K.
4. Build a grounded prompt and call Ollama (llama3.1:8b by default).
5. Return answer + structured source list.

Reranking
---------
Uses cross-encoder/ms-marco-MiniLM-L-6-v2 (~22 MB, CPU-friendly).
Loaded lazily: only if rerank=True and the package is available.
"""

from __future__ import annotations

import warnings
import logging
from typing import Optional

import numpy as np

logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning)

from .build_index import IndexBuilder
from .embed import EmbeddingModel
from .config import (
    EMBEDDING_MODEL, RERANKER_MODEL, OLLAMA_MODEL,
    INDEX_DIR, TOP_K, TOP_K_BEFORE_RERANK,
)


# ── Prompt templates ──────────────────────────────────────────────────────────

_SYSTEM = (
    "You are a focused study assistant for the Human Resources Management course. "
    "Answer questions using ONLY the lecture slide excerpts provided. "
    "Be thorough, educational, and always cite the slide numbers. "
    "If the supplied context is insufficient, say so clearly — do not invent information."
)

_USER_TEMPLATE = """\
Below are excerpts from lecture slides. Use them to answer the question.

━━━ CONTEXT ━━━
{context}
━━━━━━━━━━━━━━━

Question: {question}

Answer the question based solely on the context above. Cite slide numbers \
(e.g. "Slide 45 explains…"). If the context doesn't cover the topic, \
state that clearly.
"""


# ── Reranker (lazy singleton) ─────────────────────────────────────────────────

_reranker = None

def _get_reranker():
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder(RERANKER_MODEL)
            print("  Reranker loaded (cross-encoder/ms-marco-MiniLM-L-6-v2)")
        except Exception as e:
            print(f"  Reranker unavailable ({e}) – using FAISS scores only")
            _reranker = False
    return _reranker if _reranker else None


# ── RAG Engine ────────────────────────────────────────────────────────────────

class RAGEngine:
    def __init__(
        self,
        index_dir: str = str(INDEX_DIR),
        embedding_model: str = EMBEDDING_MODEL,
        device: str = "auto",
    ):
        ib = IndexBuilder(index_dir)
        if not ib.exists():
            raise FileNotFoundError(
                f"No index found at '{index_dir}'. "
                "Run  python build.py  on the VM first."
            )
        self.index, self.chunks = ib.load()
        stats = ib.stats()
        print(f"Index loaded: {stats['chunks']} chunks, dim={stats['dim']}")

        self.embedder = EmbeddingModel(model_name=embedding_model, device=device)

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = TOP_K, rerank: bool = True) -> list[dict]:
        q_vec = self.embedder.embed_query(query).reshape(1, -1)

        k = TOP_K_BEFORE_RERANK if rerank else top_k
        scores, idxs = self.index.search(q_vec, min(k, len(self.chunks)))

        results: list[dict] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            c = dict(self.chunks[idx])
            c["_faiss_score"] = float(score)
            results.append(c)

        if rerank and len(results) > top_k:
            reranker = _get_reranker()
            if reranker:
                pairs  = [(query, c["text"]) for c in results]
                xscores = reranker.predict(pairs, show_progress_bar=False)
                for c, s in zip(results, xscores):
                    c["_rerank_score"] = float(s)
                results.sort(key=lambda c: c["_rerank_score"], reverse=True)
            # If no reranker, FAISS scores are already sorted

        return results[:top_k]

    # ── Context formatting ────────────────────────────────────────────────────

    @staticmethod
    def _fmt_context(chunks: list[dict]) -> str:
        parts = []
        for i, c in enumerate(chunks, 1):
            title_str = f"  Topic: {c['titles'][0]}" if c.get("titles") else ""
            header = (
                f"[Excerpt {i} | File: {c['source']} | "
                f"Slides: {c['page_range']}{title_str}]"
            )
            parts.append(f"{header}\n{c['text']}")
        return "\n\n".join(parts)

    # ── Answer generation ─────────────────────────────────────────────────────

    def ask(
        self,
        question: str,
        top_k: int = TOP_K,
        rerank: bool = True,
        model: str = OLLAMA_MODEL,
        stream: bool = False,
    ) -> dict:
        """
        Full RAG pipeline.

        Returns:
            {
              "answer":  str,
              "sources": [{"source", "pages", "title", "score"}, …],
              "chunks":  list[dict]   # raw retrieved chunks
            }
        """
        import ollama as _ollama

        chunks = self.retrieve(question, top_k=top_k, rerank=rerank)
        if not chunks:
            return {"answer": "No relevant slides found.", "sources": [], "chunks": []}

        context = self._fmt_context(chunks)
        prompt  = _USER_TEMPLATE.format(context=context, question=question)

        if stream:
            # Return a streaming generator; caller handles printing
            def _gen():
                for part in _ollama.chat(
                    model=model,
                    messages=[
                        {"role": "system",  "content": _SYSTEM},
                        {"role": "user",    "content": prompt},
                    ],
                    options={"temperature": 0.1, "num_predict": 1024},
                    stream=True,
                ):
                    yield part["message"]["content"]
            return {"answer": _gen(), "sources": _build_sources(chunks), "chunks": chunks}

        def _chat(extra_opts: dict = {}):
            return _ollama.chat(
                model=model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
                options={"temperature": 0.1, "num_predict": 1024, **extra_opts},
            )

        try:
            resp = _chat()
        except Exception as e:
            if "out of memory" in str(e).lower() or "cudamalloc" in str(e).lower():
                print("  [WARN] Ollama GPU OOM – retrying on CPU (num_gpu=0)")
                resp = _chat({"num_gpu": 0})
            else:
                raise
        answer = resp["message"]["content"]
        return {"answer": answer, "sources": _build_sources(chunks), "chunks": chunks}


def _build_sources(chunks: list[dict]) -> list[dict]:
    out = []
    for c in chunks:
        score = c.get("_rerank_score", c.get("_faiss_score", 0.0))
        out.append({
            "source": c["source"],
            "pages":  c["page_range"],
            "title":  c["titles"][0] if c.get("titles") else "",
            "score":  round(score, 4),
        })
    return out
