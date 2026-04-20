"""
embed.py – GPU/CPU-aware embedding generation.

Uses BAAI/bge-small-en-v1.5 (33M params, 384-dim):
  • Trained specifically for retrieval tasks (asymmetric search)
  • Produces L2-normalized vectors → cosine similarity = dot product
  • Fast enough to embed ~700 chunks in <30 s on CPU

Device selection
----------------
1. If CUDA is available AND free VRAM ≥ MIN_VRAM_MB → use GPU
2. Otherwise → CPU (still <60 s for typical lecture decks)
"""

from __future__ import annotations

from typing import Optional

import warnings
import logging
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Suppress noisy HuggingFace / transformers load messages
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning)

from .config import (
    EMBEDDING_MODEL, MIN_VRAM_MB,
    EMBED_BATCH_GPU, EMBED_BATCH_CPU,
)


def _free_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free, _ = torch.cuda.mem_get_info()
    return free / (1024 ** 2)


def _pick_device(requested: Optional[str]) -> str:
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        free = _free_vram_mb()
        if free >= MIN_VRAM_MB:
            print(f"  GPU detected – {free:.0f} MB free VRAM → using CUDA")
            return "cuda"
        else:
            print(f"  GPU detected but only {free:.0f} MB free "
                  f"(need {MIN_VRAM_MB} MB) → falling back to CPU")
    return "cpu"


class EmbeddingModel:
    """Thin wrapper around SentenceTransformer with batching and progress."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = "auto"):
        self.device = _pick_device(device)
        print(f"Loading embedding model '{model_name}' on {self.device} …")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.dim = self.model.get_embedding_dimension()
        self.batch_size = EMBED_BATCH_GPU if self.device == "cuda" else EMBED_BATCH_CPU
        print(f"  dim={self.dim}, batch_size={self.batch_size}")

    def embed(self, texts: list[str], desc: str = "Embedding") -> np.ndarray:
        """
        Embed a list of texts.

        Returns float32 numpy array of shape (N, dim), L2-normalised
        so that inner-product == cosine similarity.
        Falls back to CPU automatically on CUDA OOM.
        """
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,   # critical for IndexFlatIP cosine search
                convert_to_numpy=True,
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and self.device == "cuda":
                print(f"\n  [WARN] CUDA OOM – falling back to CPU embedding")
                import torch
                torch.cuda.empty_cache()
                self.device = "cpu"
                self.model = self.model.to("cpu")
                self.batch_size = EMBED_BATCH_CPU
                embeddings = self.model.encode(
                    texts,
                    batch_size=self.batch_size,
                    show_progress_bar=True,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )
            else:
                raise
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string (no progress bar, no batching).
        Returns shape (dim,).
        """
        vec = self.model.encode(
            [query],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec[0].astype(np.float32)
