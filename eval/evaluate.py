"""Evaluate retrieval and answer quality on a hand-written question set.

Metrics
- hit_rate@k: the expected page is among the top-k retrieved chunks
- mrr: mean reciprocal rank of the expected page
- grounded: share of answer sentences whose content words mostly appear in the
  retrieved sources (a cheap faithfulness proxy, not an LLM judge)
- abstain_ok: for unanswerable questions (source = null), the assistant says it
  could not find the answer

    python -m eval.evaluate --questions eval/questions.jsonl --top-k 5
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean

from app.config import get_settings
from app.providers import build_chat_model, build_embedder
from app.rag import NOT_FOUND, RagPipeline
from app.store import VectorStore

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set(
    "the a an of to and or is are be for in on at by with from that this it as was were what which when how".split()
)


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def grounded_score(answer: str, context: str, threshold: float = 0.6) -> float:
    ctx = _content_words(context)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\[\d+\]", "", answer)) if _content_words(s)]
    if not sentences:
        return 1.0
    ok = [len(_content_words(s) & ctx) / len(_content_words(s)) >= threshold for s in sentences]
    return sum(ok) / len(ok)


def evaluate(pipeline: RagPipeline, questions: list[dict], top_k: int) -> dict:
    rows, hits, rrs, grounded, abstain = [], [], [], [], []
    for q in questions:
        ans = pipeline.ask(q["question"], top_k)
        ranks = [c.n for c in ans.citations if c.source == q["source"] and c.page == q["page"]]
        if q["source"] is None:
            ok = NOT_FOUND.lower().rstrip(".") in ans.answer.lower()
            abstain.append(ok)
        else:
            hits.append(bool(ranks))
            rrs.append(1 / ranks[0] if ranks else 0.0)
            grounded.append(grounded_score(ans.answer, " ".join(c.excerpt for c in ans.citations)))
        rows.append(
            {
                "question": q["question"],
                "answer": ans.answer,
                "rank": ranks[0] if ranks else None,
                "latency_ms": ans.latency_ms,
            }
        )
    return {
        "n": len(questions),
        f"hit_rate@{top_k}": round(mean(hits), 3) if hits else None,
        "mrr": round(mean(rrs), 3) if rrs else None,
        "grounded": round(mean(grounded), 3) if grounded else None,
        "abstain_ok": round(mean(abstain), 3) if abstain else None,
        "avg_latency_ms": round(mean(r["latency_ms"] for r in rows)),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.0, help="drop hits below this similarity")
    args = parser.parse_args()

    s = get_settings()
    store = VectorStore(build_embedder(s), s.chroma_path, s.collection_name)
    pipeline = RagPipeline(store, build_chat_model(s), top_k=args.top_k, min_score=args.min_score)
    questions = [json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
    report = evaluate(pipeline, questions, args.top_k)
    rows = report.pop("rows")
    for r in rows:
        print(f"- rank={r['rank']!s:>4}  {r['question']}\n    -> {r['answer'][:120]}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
