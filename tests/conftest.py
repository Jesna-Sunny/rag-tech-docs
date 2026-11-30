import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from scripts.make_sample_pdf import make_pdf


@pytest.fixture
def sample_pdf(tmp_path):
    return make_pdf(tmp_path / "sample_datasheet.pdf")


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        llm_provider="fake",
        embedding_provider="fake",
        chroma_path=str(tmp_path / "chroma"),
        collection_name="test",
        chunk_size=300,
        chunk_overlap=40,
        top_k=3,
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c
