#!/usr/bin/env python3
"""
ask.py – Interactive / single-shot Q&A interface for the HR-RAG system.

Usage
-----
  # Interactive REPL (recommended):
  python ask.py

  # Single question:
  python ask.py "What is the difference between job description and job spec?"

  # Show retrieved slide text:
  python ask.py --verbose "Explain HRM planning process"

  # Without LLM (just show retrieved slides, useful if Ollama is not running):
  python ask.py --no-llm "Define strategic HRM"

  # Tune retrieval:
  python ask.py --top-k 7 "Describe performance appraisal methods"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.query  import RAGEngine
from src.config import INDEX_DIR, TOP_K, OLLAMA_MODEL

try:
    from rich.console import Console
    from rich.panel   import Panel
    from rich.text    import Text
    _rich = True
    _con  = Console()
except ImportError:
    _rich = False


# ── Display helpers ───────────────────────────────────────────────────────────

def _hr(char="─", width=64):
    print(char * width)

def _print_answer(result: dict, verbose: bool = False, no_llm: bool = False):
    if _rich:
        _print_rich(result, verbose, no_llm)
    else:
        _print_plain(result, verbose, no_llm)

def _print_plain(result: dict, verbose: bool, no_llm: bool):
    if not no_llm:
        _hr("=")
        print("ANSWER")
        _hr("=")
        print(result.get("answer", ""))

    _hr()
    print("SOURCES (retrieved slides)")
    _hr()
    for i, s in enumerate(result["sources"], 1):
        t = f"  [{s['title']}]" if s["title"] else ""
        print(f"  {i}. {s['source']}  slides {s['pages']}{t}  "
              f"(score {s['score']:.4f})")

    if verbose:
        _hr()
        print("RETRIEVED CONTEXT")
        _hr()
        for c in result["chunks"]:
            print(f"\n[Slides {c['page_range']}  {c.get('titles',[''])[0]}]")
            preview = c["text"]
            if len(preview) > 600:
                preview = preview[:600] + " …"
            print(preview)

def _print_rich(result: dict, verbose: bool, no_llm: bool):
    if not no_llm:
        _con.print(Panel(result.get("answer", ""), title="[bold green]Answer[/]",
                         border_style="green"))

    src_lines = []
    for i, s in enumerate(result["sources"], 1):
        t = f"  [dim]{s['title']}[/]" if s["title"] else ""
        src_lines.append(
            f"  [cyan]{i}.[/] {s['source']}  slides [yellow]{s['pages']}[/]{t}  "
            f"[dim](score {s['score']:.4f})[/]"
        )
    _con.print(Panel("\n".join(src_lines), title="[bold blue]Sources[/]",
                     border_style="blue"))

    if verbose:
        for c in result["chunks"]:
            header = f"Slides {c['page_range']}"
            if c.get("titles"):
                header += f" – {c['titles'][0]}"
            preview = c["text"]
            if len(preview) > 600:
                preview = preview[:600] + " …"
            _con.print(Panel(preview, title=f"[dim]{header}[/]",
                             border_style="dim"))


# ── Core query ────────────────────────────────────────────────────────────────

def run_query(engine: RAGEngine, question: str, args) -> None:
    if args.no_llm:
        # Retrieval only
        chunks = engine.retrieve(question, top_k=args.top_k, rerank=not args.no_rerank)
        result = {
            "answer":  "",
            "sources": [
                {
                    "source": c["source"],
                    "pages":  c["page_range"],
                    "title":  c["titles"][0] if c.get("titles") else "",
                    "score":  round(c.get("_rerank_score", c.get("_faiss_score", 0)), 4),
                }
                for c in chunks
            ],
            "chunks": chunks,
        }
        _print_answer(result, verbose=True, no_llm=True)
    else:
        if not args.no_stream and _rich:
            # Streaming answer with rich
            chunks = engine.retrieve(question, top_k=args.top_k, rerank=not args.no_rerank)
            from src.query import _build_sources, RAGEngine as _RE, _SYSTEM, _USER_TEMPLATE
            import ollama as _ol

            context = engine._fmt_context(chunks)
            prompt  = _USER_TEMPLATE.format(context=context, question=question)
            _con.rule("[green]Answer[/]")
            full = ""
            def _stream_chat(extra_opts={}):
                return _ol.chat(
                    model=args.model,
                    messages=[
                        {"role": "system", "content": _SYSTEM},
                        {"role": "user",   "content": prompt},
                    ],
                    options={"temperature": 0.1, "num_predict": 1024, **extra_opts},
                    stream=True,
                )
            try:
                stream_iter = _stream_chat()
                # Peek at first element to catch OOM early
                stream_iter = iter(stream_iter)
                first = next(stream_iter)
            except Exception as e:
                if "out of memory" in str(e).lower() or "cudamalloc" in str(e).lower():
                    print("[WARN] Ollama GPU OOM – retrying on CPU")
                    stream_iter = iter(_stream_chat({"num_gpu": 0}))
                    first = next(stream_iter)
                else:
                    raise
            import itertools
            for part in itertools.chain([first], stream_iter):
                token = part["message"]["content"]
                print(token, end="", flush=True)
                full += token
            print()
            result = {
                "answer":  full,
                "sources": _build_sources(chunks),
                "chunks":  chunks,
            }
            _print_plain(result, verbose=args.verbose, no_llm=True)  # print sources
        else:
            print("Thinking …")
            result = engine.ask(
                question,
                top_k=args.top_k,
                rerank=not args.no_rerank,
                model=args.model,
            )
            _print_answer(result, verbose=args.verbose, no_llm=False)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Ask questions about your HR lecture slides"
    )
    ap.add_argument("question", nargs="?",
                    help="Question (omit for interactive mode)")
    ap.add_argument("--index-dir",  default=str(INDEX_DIR))
    ap.add_argument("--top-k",      type=int, default=TOP_K)
    ap.add_argument("--model",      default=OLLAMA_MODEL)
    ap.add_argument("--no-rerank",  action="store_true")
    ap.add_argument("--no-llm",     action="store_true",
                    help="Skip LLM, just show retrieved slides")
    ap.add_argument("--no-stream",  action="store_true",
                    help="Disable streaming (get full answer at once)")
    ap.add_argument("--verbose",    action="store_true",
                    help="Show retrieved slide text")
    ap.add_argument("--device",     default="auto",
                    choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    # ── Load engine ───────────────────────────────────────────────────────────
    try:
        engine = RAGEngine(index_dir=args.index_dir, device=args.device)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    # ── Single question mode ──────────────────────────────────────────────────
    if args.question:
        run_query(engine, args.question, args)
        return

    # ── Interactive REPL ──────────────────────────────────────────────────────
    if _rich:
        _con.print(Panel(
            "[bold]HR-RAG Study Assistant[/]\n"
            "Ask anything about your lecture slides.\n\n"
            "[dim]Commands: 'quit'  'verbose'  'no-llm'  'help'[/]",
            border_style="cyan"
        ))
    else:
        print("\nHR-RAG Study Assistant")
        print("Ask anything about your lecture slides.")
        print("Commands: quit | verbose | no-llm | help\n")

    verbose = args.verbose
    no_llm  = args.no_llm

    while True:
        try:
            prompt = input("\nQuestion: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not prompt:
            continue

        cmd = prompt.lower()
        if cmd in ("quit", "exit", "q"):
            print("Bye!")
            break
        if cmd == "verbose":
            verbose = not verbose
            print(f"Verbose mode: {'on' if verbose else 'off'}")
            continue
        if cmd == "no-llm":
            no_llm = not no_llm
            print(f"LLM mode: {'off (retrieval only)' if no_llm else 'on'}")
            continue
        if cmd == "help":
            print("  verbose  – toggle showing raw slide text")
            print("  no-llm   – toggle LLM generation (retrieval-only mode)")
            print("  quit     – exit")
            continue

        # Temporarily override args for this query
        _args = argparse.Namespace(**vars(args))
        _args.verbose = verbose
        _args.no_llm  = no_llm
        try:
            run_query(engine, prompt, _args)
        except Exception as e:
            print(f"[ERROR] {e}")


if __name__ == "__main__":
    main()
