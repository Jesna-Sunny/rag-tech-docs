"""Command line: ingest a folder of PDFs or ask a question without running the API.

python -m app.cli ingest docs/
python -m app.cli ask "What is the rated voltage of the converter?"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.ingest import load_pdf
from app.logging_config import setup_logging
from app.providers import build_chat_model, build_embedder
from app.rag import RagPipeline
from app.store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="index every PDF in a folder")
    ing.add_argument("folder", type=Path)
    q = sub.add_parser("ask", help="ask a question")
    q.add_argument("question")
    q.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    s = get_settings()
    setup_logging("WARNING")
    store = VectorStore(build_embedder(s), s.chroma_path, s.collection_name)

    if args.cmd == "ingest":
        pdfs = sorted(args.folder.glob("**/*.pdf"))
        for pdf in pdfs:
            store.delete_source(pdf.name)
            n = store.add(load_pdf(pdf, s.chunk_size, s.chunk_overlap))
            print(f"{pdf.name}: {n} chunks")
        print(f"Indexed {len(pdfs)} PDFs, {store.count()} chunks in total.")
    else:
        answer = RagPipeline(store, build_chat_model(s), top_k=s.top_k).ask(args.question, args.top_k)
        print(answer.answer, "\n")
        for c in answer.citations:
            print(f"[{c.n}] {c.source}, page {c.page} (score {c.score})")
        print(json.dumps({"latency_ms": answer.latency_ms, "tokens": answer.prompt_tokens + answer.completion_tokens}))


if __name__ == "__main__":
    main()
