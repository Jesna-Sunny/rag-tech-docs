"""Provider-agnostic LLM and embedding layer.

Switch between Azure OpenAI (cloud), OpenAI, Ollama (local) or a deterministic
fake (for tests and CI) with the LLM_PROVIDER / EMBEDDING_PROVIDER settings.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from app.config import Settings


@dataclass
class ChatResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    extra: dict = field(default_factory=dict)


class ChatModel(Protocol):
    def chat(self, system: str, user: str) -> ChatResult: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


# --------------------------------------------------------------------------- OpenAI / Azure


class _OpenAIChat:
    def __init__(self, client, model: str, temperature: float, max_tokens: int):
        self.client, self.model = client, model
        self.temperature, self.max_tokens = temperature, max_tokens

    def chat(self, system: str, user: str) -> ChatResult:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        usage = resp.usage
        return ChatResult(
            text=resp.choices[0].message.content or "",
            model=self.model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


class _OpenAIEmbedder:
    def __init__(self, client, model: str, batch_size: int = 64):
        self.client, self.model, self.batch_size = client, model, batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + self.batch_size])
            out.extend(d.embedding for d in resp.data)
        return out


def _azure_client(s: Settings):
    from openai import AzureOpenAI

    if not (s.azure_openai_endpoint and s.azure_openai_api_key):
        raise ValueError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY must be set for the azure provider")
    return AzureOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        api_version=s.azure_openai_api_version,
    )


def _openai_client(s: Settings):
    from openai import OpenAI

    if not s.openai_api_key:
        raise ValueError("OPENAI_API_KEY must be set for the openai provider")
    return OpenAI(api_key=s.openai_api_key)


# --------------------------------------------------------------------------- Ollama


class _OllamaChat:
    def __init__(self, base_url: str, model: str, temperature: float, max_tokens: int):
        self.base_url, self.model = base_url.rstrip("/"), model
        self.temperature, self.max_tokens = temperature, max_tokens

    def chat(self, system: str, user: str) -> ChatResult:
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
            },
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()
        return ChatResult(
            text=data["message"]["content"],
            model=self.model,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
        )


class _OllamaEmbedder:
    def __init__(self, base_url: str, model: str):
        self.base_url, self.model = base_url.rstrip("/"), model

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = httpx.post(f"{self.base_url}/api/embed", json={"model": self.model, "input": texts}, timeout=300)
        resp.raise_for_status()
        return resp.json()["embeddings"]


# --------------------------------------------------------------------------- Fake (tests / CI)

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "the and for are was were what which when where how should must does with from that this into than then".split()
)


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder. No network, good enough for tests."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for word in _WORD.findall(text.lower()):
                if word in _STOP or len(word) < 3:
                    continue
                idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FakeChat:
    """Echoes the first retrieved source so the pipeline can be tested end to end."""

    model = "fake"

    def chat(self, system: str, user: str) -> ChatResult:
        match = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\n\[2\]|\n\nQuestion:)", user, re.S)
        first = match.group(1).strip() if match else "I could not find this in the documents."
        sentence = first.split(". ")[0].rstrip(".")
        text = f"{sentence} [1]." if match else first
        return ChatResult(
            text=text, model=self.model, prompt_tokens=len(user.split()), completion_tokens=len(text.split())
        )


# --------------------------------------------------------------------------- factories


def build_chat_model(s: Settings) -> ChatModel:
    if s.llm_provider == "azure":
        return _OpenAIChat(_azure_client(s), s.azure_openai_chat_deployment, s.temperature, s.max_answer_tokens)
    if s.llm_provider == "openai":
        return _OpenAIChat(_openai_client(s), s.openai_chat_model, s.temperature, s.max_answer_tokens)
    if s.llm_provider == "ollama":
        return _OllamaChat(s.ollama_base_url, s.ollama_chat_model, s.temperature, s.max_answer_tokens)
    return FakeChat()


def build_embedder(s: Settings) -> Embedder:
    if s.embedding_provider == "azure":
        return _OpenAIEmbedder(_azure_client(s), s.azure_openai_embedding_deployment)
    if s.embedding_provider == "openai":
        return _OpenAIEmbedder(_openai_client(s), s.openai_embedding_model)
    if s.embedding_provider == "ollama":
        return _OllamaEmbedder(s.ollama_base_url, s.ollama_embedding_model)
    return FakeEmbedder()
