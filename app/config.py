"""Application settings, loaded from environment variables or a .env file."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["azure", "openai", "ollama", "fake"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Which backend to use for chat completions and for embeddings.
    llm_provider: Provider = "ollama"
    embedding_provider: Provider = "ollama"

    # Azure OpenAI
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str = "gpt-4o-mini"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"

    # OpenAI (non-Azure)
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Ollama (local)
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "mistral"
    ollama_embedding_model: str = "nomic-embed-text"

    # Retrieval
    chroma_path: str = "data/chroma"
    collection_name: str = "tech_docs"
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5

    # Generation
    temperature: float = 0.0
    max_answer_tokens: int = 600

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
