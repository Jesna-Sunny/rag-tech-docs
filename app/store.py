"""ChromaDB vector store. Embeddings are computed by our own Embedder, never by Chroma."""

from __future__ import annotations

from dataclasses import dataclass

import chromadb

from app.ingest import Chunk
from app.providers import Embedder


@dataclass
class Hit:
    text: str
    source: str
    page: int
    score: float  # cosine similarity, higher is better


class VectorStore:
    def __init__(self, embedder: Embedder, path: str | None, collection: str):
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def add(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        vectors = self.embedder.embed([c.text for c in chunks])
        self.collection.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=vectors,
        )
        return len(chunks)

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def search(self, query: str, k: int) -> list[Hit]:
        if self.collection.count() == 0:
            return []
        [vector] = self.embedder.embed([query])
        res = self.collection.query(
            query_embeddings=[vector],
            n_results=min(k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(text=doc, source=meta["source"], page=int(meta["page"]), score=round(1.0 - dist, 4))
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True)
        ]

    def sources(self) -> list[str]:
        metas = self.collection.get(include=["metadatas"])["metadatas"] or []
        return sorted({m["source"] for m in metas})

    def count(self) -> int:
        return self.collection.count()
