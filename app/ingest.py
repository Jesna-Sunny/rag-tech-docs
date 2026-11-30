"""PDF parsing and chunking.

Each page is parsed with PyMuPDF. Tables detected on a page are converted to
Markdown so their structure survives chunking. Chunks keep their source file
and page number so every answer can cite where it came from.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int  # 1-based
    chunk_index: int

    @property
    def metadata(self) -> dict:
        return {"source": self.source, "page": self.page, "chunk_index": self.chunk_index}


def _page_text(page: pymupdf.Page) -> str:
    parts = [page.get_text("text").strip()]
    try:
        tables = page.find_tables()
        for table in tables.tables:
            md = table.to_markdown(clean=True).strip()
            if md:
                parts.append(f"Table:\n{md}")
    except Exception:  # table detection is best effort
        pass
    return "\n\n".join(p for p in parts if p)


def parse_pdf(data: bytes) -> list[tuple[int, str]]:
    """Return (page_number, text) for every non-empty page."""
    pages = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            text = _page_text(page)
            if text:
                pages.append((i, text))
    return pages


def chunk_pages(pages: list[tuple[int, str]], source: str, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for page_no, text in pages:
        for piece in splitter.split_text(text):
            idx = len(chunks)
            digest = hashlib.sha1(f"{source}:{page_no}:{idx}:{piece}".encode()).hexdigest()[:16]
            chunks.append(Chunk(id=digest, text=piece, source=source, page=page_no, chunk_index=idx))
    return chunks


def load_pdf(path: str | Path, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    path = Path(path)
    return chunk_pages(parse_pdf(path.read_bytes()), path.name, chunk_size, chunk_overlap)
