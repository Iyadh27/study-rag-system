#!/usr/bin/env python3
"""
build.py – Ingest PDFs → embed → build FAISS index.

Run on the VM (GPU available):
    python build.py                    # process all PDFs in data/pdfs/
    python build.py --force            # ignore cache, rebuild everything
    python build.py --device cpu       # force CPU even if GPU is present

Incremental updates:
    Drop a new/updated PDF into data/pdfs/ and re-run.
    Only changed PDFs are re-parsed; embeddings are recomputed only when needed.
    Commit data/processed/ and data/index/ to push updates to GitHub.
"""

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from src.ingest     import process_pdf, pdf_checksum
from src.embed      import EmbeddingModel
from src.build_index import IndexBuilder
from src.config     import (
    PDF_DIR, PROCESSED_DIR, INDEX_DIR,
    EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
)


# ── Manifest helpers ──────────────────────────────────────────────────────────

def _load_manifest(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}

def _save_manifest(path: Path, m: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m, indent=2))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Build HR-RAG index from PDFs")
    ap.add_argument("--pdf-dir",       default=str(PDF_DIR))
    ap.add_argument("--processed-dir", default=str(PROCESSED_DIR))
    ap.add_argument("--index-dir",     default=str(INDEX_DIR))
    ap.add_argument("--force",  action="store_true", help="Ignore cache, rebuild all")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()

    pdf_dir       = Path(args.pdf_dir)
    processed_dir = Path(args.processed_dir)
    index_dir     = Path(args.index_dir)
    manifest_path = processed_dir / "manifest.json"

    processed_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    # ── Discover PDFs ─────────────────────────────────────────────────────────
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"[ERROR] No PDFs found in {pdf_dir}")
        sys.exit(1)
    print(f"Found {len(pdfs)} PDF(s): {[p.name for p in pdfs]}")

    manifest = _load_manifest(manifest_path) if not args.force else {}

    # ── Phase 1: Parse PDFs → chunks (incremental) ───────────────────────────
    all_chunks: list[dict] = []
    changed: list[str]    = []

    for pdf in pdfs:
        chk = pdf_checksum(str(pdf))
        cache = processed_dir / f"{pdf.stem}_chunks.json"

        if (
            not args.force
            and pdf.name in manifest
            and manifest[pdf.name].get("checksum") == chk
            and cache.exists()
        ):
            print(f"  {pdf.name}: unchanged → loading cached chunks")
            chunks = json.loads(cache.read_text())
        else:
            chunks = process_pdf(str(pdf))
            cache.write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
            manifest[pdf.name] = {"checksum": chk, "n_chunks": len(chunks)}
            changed.append(pdf.name)

        all_chunks.extend(chunks)

    print(f"\nTotal chunks: {len(all_chunks)}  "
          f"({'all rebuilt' if changed else 'all cached'})")

    # ── Phase 2: Embed (only if something changed or no cache) ───────────────
    emb_cache   = processed_dir / "all_embeddings.npy"
    chunks_cache = processed_dir / "all_chunks.json"

    if (
        not args.force
        and not changed
        and emb_cache.exists()
        and chunks_cache.exists()
    ):
        print("No PDFs changed → loading cached embeddings")
        all_embeddings = np.load(str(emb_cache))
        all_chunks     = json.loads(chunks_cache.read_text())
    else:
        embedder = EmbeddingModel(model_name=EMBEDDING_MODEL, device=args.device)
        print(f"\nEmbedding {len(all_chunks)} chunks …")
        texts          = [c["text"] for c in all_chunks]
        all_embeddings = embedder.embed(texts, desc="Embedding chunks")

        np.save(str(emb_cache), all_embeddings)
        chunks_cache.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False))
        print(f"  Embeddings saved: {all_embeddings.shape}  "
              f"({emb_cache.stat().st_size / 1024:.0f} KB)")

    # ── Phase 3: Build FAISS index ────────────────────────────────────────────
    builder = IndexBuilder(str(index_dir))
    builder.build(all_chunks, all_embeddings)

    # ── Save manifest ─────────────────────────────────────────────────────────
    _save_manifest(manifest_path, manifest)

    print("\n" + "="*60)
    print("BUILD COMPLETE")
    print("="*60)
    print(f"  Chunks   : {len(all_chunks)}")
    print(f"  Index    : {index_dir}/faiss.index")
    print(f"  Metadata : {index_dir}/metadata.json")
    print()
    print("Push to GitHub:")
    print("  git add data/processed/ data/index/")
    print("  git commit -m 'Update RAG index'")
    print("  git push")
    print()
    print("Then on your laptop:")
    print("  git pull && python ask.py")


if __name__ == "__main__":
    main()
