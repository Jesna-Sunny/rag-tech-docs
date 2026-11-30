"""FastAPI service: upload PDFs, ask questions, get answers with page-level citations."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import __version__
from app.config import Settings, get_settings
from app.ingest import chunk_pages, parse_pdf
from app.logging_config import setup_logging
from app.providers import build_chat_model, build_embedder
from app.rag import RagPipeline
from app.store import VectorStore

log = logging.getLogger("api")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_MB = 50


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(settings.log_level)
        store = VectorStore(build_embedder(settings), settings.chroma_path or None, settings.collection_name)
        app.state.settings = settings
        app.state.store = store
        app.state.rag = RagPipeline(store, build_chat_model(settings), top_k=settings.top_k)
        log.info("started", extra={"llm": settings.llm_provider, "embeddings": settings.embedding_provider})
        yield

    app = FastAPI(title="RAG Assistant for Technical Documents", version=__version__, lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(request: Request):
        s = request.app.state.settings
        return {
            "status": "ok",
            "version": __version__,
            "llm_provider": s.llm_provider,
            "embedding_provider": s.embedding_provider,
            "chunks": request.app.state.store.count(),
        }

    @app.get("/documents")
    def documents(request: Request):
        return {"documents": request.app.state.store.sources()}

    @app.post("/documents", status_code=201)
    async def upload(request: Request, file: Annotated[UploadFile, File()]):
        name = Path(file.filename or "").name
        if not name.lower().endswith(".pdf"):
            raise HTTPException(400, "Only PDF files are supported")
        data = await file.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
        try:
            pages = parse_pdf(data)
        except Exception as exc:
            raise HTTPException(400, f"Could not read PDF: {exc}") from exc
        if not pages:
            raise HTTPException(422, "No extractable text found (scanned PDFs need OCR first)")

        s = request.app.state.settings
        store: VectorStore = request.app.state.store
        store.delete_source(name)  # re-uploading a file replaces it
        chunks = chunk_pages(pages, name, s.chunk_size, s.chunk_overlap)
        added = store.add(chunks)
        log.info("document ingested", extra={"source": name, "pages": len(pages), "chunks": added})
        return {"source": name, "pages": len(pages), "chunks": added}

    @app.delete("/documents/{name}", status_code=204)
    def delete(request: Request, name: str):
        request.app.state.store.delete_source(name)

    @app.post("/ask")
    def ask(request: Request, body: AskRequest):
        answer = request.app.state.rag.ask(body.question, body.top_k)
        return answer.to_dict()

    return app


app = create_app()
