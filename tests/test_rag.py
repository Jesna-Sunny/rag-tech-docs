import uuid

from app.ingest import load_pdf
from app.providers import FakeChat, FakeEmbedder
from app.rag import NOT_FOUND, RagPipeline, build_prompt
from app.store import VectorStore
from eval.evaluate import grounded_score


def _pipeline(sample_pdf, k=3):
    store = VectorStore(FakeEmbedder(), path=None, collection=f"t-{uuid.uuid4().hex}")
    store.add(load_pdf(sample_pdf, 300, 40))
    return RagPipeline(store, FakeChat(), top_k=k), store


def test_retrieval_finds_the_right_page(sample_pdf):
    _, store = _pipeline(sample_pdf)
    hits = store.search("When should the fine filters be replaced?", 3)
    assert hits[0].page == 3
    assert hits[0].score >= hits[-1].score


def test_answer_has_citations(sample_pdf):
    rag, _ = _pipeline(sample_pdf)
    ans = rag.ask("What is the maximum coolant inlet temperature?")
    assert ans.citations and ans.citations[0].page == 2
    assert "[1]" in ans.answer
    assert ans.latency_ms >= 0 and ans.prompt_tokens > 0


def test_empty_store_abstains():
    rag = RagPipeline(VectorStore(FakeEmbedder(), None, f"empty-{uuid.uuid4().hex}"), FakeChat())
    ans = rag.ask("anything?")
    assert ans.answer == NOT_FOUND and ans.citations == []


def test_prompt_numbers_sources(sample_pdf):
    _, store = _pipeline(sample_pdf)
    prompt = build_prompt("q", store.search("pump", 2))
    assert "[1] (source: sample_datasheet.pdf" in prompt and "[2]" in prompt


def test_grounded_score():
    ctx = "The maximum coolant inlet temperature is 45 degC."
    assert grounded_score("The maximum coolant inlet temperature is 45 degC [1].", ctx) == 1.0
    assert grounded_score("The unit costs four million euros.", ctx) == 0.0
