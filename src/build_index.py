"""
build_index.py – FAISS index construction and loading.

Index choice: IndexFlatIP (exact inner-product search)
  • With L2-normalised embeddings, IP == cosine similarity.
  • Exact (no approximation) → 100 % recall.
  • Fast enough for ≤ 50 k chunks; our dataset (~700 chunks) is trivially small.
  • File size: 700 × 384 × 4 bytes ≈ 1 MB → GitHub-friendly.

The metadata JSON stores every chunk's text + metadata so the laptop only
needs the index dir to run queries.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


class IndexBuilder:
    def __init__(self, index_dir: str):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path    = self.index_dir / "faiss.index"
        self.metadata_path = self.index_dir / "metadata.json"

    # ── Build ─────────────────────────────────────────────────────────────────

    def build(self, chunks: list[dict], embeddings: np.ndarray) -> None:
        """Build and persist the FAISS index from chunks + embeddings."""
        assert len(chunks) == len(embeddings), \
            f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings"

        dim = int(embeddings.shape[1])
        n   = len(chunks)
        print(f"\nBuilding FAISS IndexFlatIP  [n={n}, dim={dim}]")

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        faiss.write_index(index, str(self.index_path))
        print(f"  Saved: {self.index_path}  "
              f"({self.index_path.stat().st_size / 1024:.0f} KB)")

        meta = {"dim": dim, "total": n, "chunks": chunks}
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {self.metadata_path}  "
              f"({self.metadata_path.stat().st_size / 1024:.0f} KB)")

    # ── Load ──────────────────────────────────────────────────────────────────

    def load(self) -> tuple[faiss.Index, list[dict]]:
        """Load and return (faiss_index, chunks_list)."""
        index = faiss.read_index(str(self.index_path))
        with open(self.metadata_path, encoding="utf-8") as f:
            meta = json.load(f)
        return index, meta["chunks"]

    def exists(self) -> bool:
        return self.index_path.exists() and self.metadata_path.exists()

    def stats(self) -> dict:
        if not self.exists():
            return {}
        with open(self.metadata_path) as f:
            meta = json.load(f)
        return {"chunks": meta["total"], "dim": meta["dim"]}
