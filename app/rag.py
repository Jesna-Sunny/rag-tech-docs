"""Retrieval-augmented generation: retrieve chunks, build a grounded prompt, answer with citations."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass

from app.providers import ChatModel
from app.store import Hit, VectorStore

log = logging.getLogger("rag")

SYSTEM_PROMPT = """You are an assistant for engineers. Answer ONLY from the numbered sources provided.
Cite every claim with the source number in square brackets, e.g. [1] or [2][3].
If the sources do not contain the answer, say "I could not find this in the documents." and nothing else.
Keep answers short and precise; keep units and values exactly as written in the sources."""

NOT_FOUND = "I could not find this in the documents."


@dataclass
class Citation:
    n: int
    source: str
    page: int
    score: float
    excerpt: str


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    model: str
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int

    def to_dict(self) -> dict:
        return asdict(self)


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{i}] (source: {h.source}, page {h.page})\n{h.text}" for i, h in enumerate(hits, start=1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


class RagPipeline:
    def __init__(self, store: VectorStore, llm: ChatModel, top_k: int = 5, min_score: float = 0.0):
        self.store, self.llm, self.top_k, self.min_score = store, llm, top_k, min_score

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        start = time.perf_counter()
        hits = [h for h in self.store.search(question, top_k or self.top_k) if h.score >= self.min_score]

        if not hits:
            text, model, p_tok, c_tok = NOT_FOUND, "none", 0, 0
        else:
            result = self.llm.chat(SYSTEM_PROMPT, build_prompt(question, hits))
            text, model = result.text.strip(), result.model
            p_tok, c_tok = result.prompt_tokens, result.completion_tokens

        citations = [
            Citation(n=i, source=h.source, page=h.page, score=h.score, excerpt=h.text[:300])
            for i, h in enumerate(hits, start=1)
        ]
        latency_ms = int((time.perf_counter() - start) * 1000)
        log.info(
            "query answered",
            extra={
                "question": question,
                "model": model,
                "latency_ms": latency_ms,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "n_hits": len(hits),
                "top_score": hits[0].score if hits else None,
            },
        )
        return Answer(question, text, citations, model, latency_ms, p_tok, c_tok)
