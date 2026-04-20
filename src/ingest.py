"""
ingest.py – PDF parsing and semantic chunking for lecture slides.

Strategy
--------
1. Open each PDF page with PyMuPDF (fitz) to get text spans + font metadata.
2. Detect the slide title: topmost text in the page's upper 30 %, with a
   font size ≥ 1.25× the median body size.
3. Detect and format tables with pdfplumber (better table heuristics).
4. Note image/diagram presence (we can't extract pixel content without a
   vision model, but we preserve surrounding captions/text).
5. Group consecutive slides into chunks targeting ~600 tokens with ~80-token
   overlap achieved by re-including the last slide from the previous window.
"""

from __future__ import annotations

import re
import json
import hashlib
import statistics
from pathlib import Path
from typing import Optional

import fitz        # PyMuPDF
import pdfplumber
import tiktoken

from .config import (
    CHUNK_SIZE, CHUNK_OVERLAP,
    TITLE_SIZE_RATIO, FOOTNOTE_MAX_SIZE, TITLE_Y_FRACTION,
)


# ── Tokeniser (cl100k_base matches most modern LLMs) ──────────────────────────
_enc = tiktoken.get_encoding("cl100k_base")


def _tok(text: str) -> int:
    return len(_enc.encode(text))


# ── Low-level helpers ─────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    """Remove control chars, collapse whitespace, keep bullet chars."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _format_table(table: list[list]) -> str:
    """Convert a pdfplumber table (list of rows) to a Markdown table."""
    if not table or not table[0]:
        return ""
    rows = []
    for row in table:
        cells = [str(c or "").replace("\n", " ").strip() for c in row]
        rows.append("| " + " | ".join(cells) + " |")
    if len(rows) >= 1:
        sep = "| " + " | ".join(["---"] * len(table[0])) + " |"
        rows.insert(1, sep)
    return "\n".join(rows)


# ── Per-page extraction ───────────────────────────────────────────────────────

def _extract_page(
    mupdf_page: fitz.Page,
    plumber_page,            # pdfplumber.Page or None
    page_num: int,
) -> Optional[dict]:
    """
    Extract structured content from one slide/page.

    Returns a dict with keys:
        page, title, body, tables, has_image, token_count
    or None if the page is blank.
    """
    page_rect = mupdf_page.rect
    page_height = page_rect.height
    title_zone_y = page_height * TITLE_Y_FRACTION

    # ── Collect all text spans with metadata ──────────────────────────────────
    raw_spans: list[dict] = []
    for block in mupdf_page.get_text("dict")["blocks"]:
        if block.get("type") != 0:   # skip image blocks
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                text = span["text"].strip()
                if not text:
                    continue
                raw_spans.append({
                    "text":  text,
                    "size":  round(span["size"], 1),
                    "bold":  bool(span.get("flags", 0) & 16),   # bit 4 = bold
                    "y":     span["origin"][1],
                    "x":     span["origin"][0],
                    "block": block["number"],
                })

    if not raw_spans:
        return None

    # ── Determine body font size (statistical median, ignoring footnotes) ─────
    body_sizes = [s["size"] for s in raw_spans if s["size"] > FOOTNOTE_MAX_SIZE]
    if not body_sizes:
        return None
    median_size = statistics.median(body_sizes)

    # ── Detect title ──────────────────────────────────────────────────────────
    title_threshold = median_size * TITLE_SIZE_RATIO
    title_candidates = [
        s for s in raw_spans
        if s["y"] < title_zone_y
        and (s["size"] >= title_threshold or (s["bold"] and s["size"] > median_size))
        and s["size"] > FOOTNOTE_MAX_SIZE
    ]

    title: Optional[str] = None
    title_texts: set[str] = set()
    if title_candidates:
        # Sort by y then x → reading order
        title_candidates.sort(key=lambda s: (round(s["y"] / 4) * 4, s["x"]))
        title = " ".join(s["text"] for s in title_candidates)
        title_texts = {s["text"] for s in title_candidates}

    # ── Extract body lines (exclude title and footnotes) ─────────────────────
    body_spans = [
        s for s in raw_spans
        if s["text"] not in title_texts
        and s["size"] > FOOTNOTE_MAX_SIZE
    ]

    # Group by approximate y-position (same line = within 4pt)
    body_lines: list[str] = []
    current_y: Optional[float] = None
    current_line: list[str] = []
    for span in sorted(body_spans, key=lambda s: (round(s["y"] / 4) * 4, s["x"])):
        if current_y is None or abs(span["y"] - current_y) > 4:
            if current_line:
                body_lines.append(" ".join(current_line))
            current_line = [span["text"]]
            current_y = span["y"]
        else:
            current_line.append(span["text"])
    if current_line:
        body_lines.append(" ".join(current_line))

    body_text = _clean("\n".join(body_lines))

    # ── Extract tables via pdfplumber ─────────────────────────────────────────
    table_texts: list[str] = []
    if plumber_page is not None:
        for tbl in (plumber_page.extract_tables() or []):
            fmt = _format_table(tbl)
            if fmt:
                table_texts.append(fmt)

    # ── Count images ──────────────────────────────────────────────────────────
    image_count = len(mupdf_page.get_images())

    # ── Assemble final text ───────────────────────────────────────────────────
    parts: list[str] = []
    if title:
        parts.append(f"[SLIDE] {title}")
    if body_text:
        parts.append(body_text)
    for t in table_texts:
        parts.append(f"[TABLE]\n{t}")
    if image_count > 0 and not table_texts:
        # Can't extract image content — note presence so the LLM knows context
        parts.append(f"[This slide contains {image_count} diagram(s)/figure(s)]")

    full_text = _clean("\n\n".join(parts))
    if not full_text:
        return None

    return {
        "page":      page_num,
        "title":     title or "",
        "text":      full_text,
        "has_table": bool(table_texts),
        "has_image": image_count > 0,
        "tokens":    _tok(full_text),
    }


# ── Chunking ──────────────────────────────────────────────────────────────────

def _make_chunk(slides: list[dict], source: str, idx: int) -> dict:
    pages = [s["page"] for s in slides]
    titles = [s["title"] for s in slides if s["title"]]
    text = "\n\n---\n\n".join(s["text"] for s in slides)
    return {
        "chunk_id":   f"chunk_{idx:04d}",
        "source":     source,
        "pages":      pages,
        "page_range": f"{min(pages)}–{max(pages)}" if len(pages) > 1 else str(pages[0]),
        "titles":     titles,
        "text":       text,
        "tokens":     _tok(text),
        "has_table":  any(s["has_table"] for s in slides),
        "has_image":  any(s["has_image"] for s in slides),
    }


def _split_oversized(slide: dict, source: str, start_idx: int) -> list[dict]:
    """Split a single very-long slide into sub-chunks by token window."""
    tokens = _enc.encode(slide["text"])
    chunks = []
    i = 0
    while i < len(tokens):
        window = tokens[i : i + CHUNK_SIZE]
        chunk_text = _enc.decode(window)
        chunks.append({
            "chunk_id":   f"chunk_{start_idx + len(chunks):04d}",
            "source":     source,
            "pages":      [slide["page"]],
            "page_range": str(slide["page"]),
            "titles":     [slide["title"]] if slide["title"] else [],
            "text":       chunk_text,
            "tokens":     len(window),
            "has_table":  slide["has_table"],
            "has_image":  slide["has_image"],
        })
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def _chunk_slides(slides: list[dict], source: str) -> list[dict]:
    """
    Group slides into chunks ≈ CHUNK_SIZE tokens.
    Overlap: when a new chunk starts, include the last slide of the previous
    window so the model can see cross-boundary context.
    """
    chunks: list[dict] = []
    window: list[dict] = []
    window_tokens = 0

    for slide in slides:
        st = slide["tokens"]

        if st > CHUNK_SIZE * 1.5:
            # Flush current window
            if window:
                chunks.append(_make_chunk(window, source, len(chunks)))
                window, window_tokens = [], 0
            # Split the huge slide on its own
            chunks.extend(_split_oversized(slide, source, len(chunks)))
            continue

        if window_tokens + st > CHUNK_SIZE and window:
            chunks.append(_make_chunk(window, source, len(chunks)))
            # Overlap: carry the last slide forward
            overlap_slide = window[-1]
            window = [overlap_slide]
            window_tokens = overlap_slide["tokens"]

        window.append(slide)
        window_tokens += st

    if window:
        chunks.append(_make_chunk(window, source, len(chunks)))

    return chunks


# ── Public API ────────────────────────────────────────────────────────────────

def process_pdf(pdf_path: str) -> list[dict]:
    """
    Parse a PDF and return a list of chunk dicts ready for embedding.

    Each chunk: {chunk_id, source, pages, page_range, titles, text, tokens,
                 has_table, has_image}
    """
    pdf_path = Path(pdf_path)
    print(f"\nParsing: {pdf_path.name}")

    slides: list[dict] = []
    mupdf_doc = fitz.open(str(pdf_path))

    with pdfplumber.open(str(pdf_path)) as plumber_doc:
        n = len(mupdf_doc)
        for i in range(n):
            if i % 50 == 0:
                print(f"  pages {i+1}/{n}…")
            plumber_page = plumber_doc.pages[i] if i < len(plumber_doc.pages) else None
            slide = _extract_page(mupdf_doc[i], plumber_page, i + 1)
            if slide:
                slides.append(slide)

    mupdf_doc.close()
    print(f"  → {len(slides)} non-blank slides extracted")

    chunks = _chunk_slides(slides, pdf_path.name)
    print(f"  → {len(chunks)} chunks created "
          f"(avg {sum(c['tokens'] for c in chunks)//max(len(chunks),1)} tokens/chunk)")
    return chunks


def pdf_checksum(pdf_path: str) -> str:
    """MD5 of the PDF bytes – used for incremental update detection."""
    h = hashlib.md5()
    with open(pdf_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
