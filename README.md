# RAG Assistant for Technical Documents

[![CI](https://github.com/<your-username>/rag-tech-docs/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/rag-tech-docs/actions/workflows/ci.yml)

Ask questions about technical PDFs, such as standards, datasheets and manuals, and get short answers where **every claim cites the source document and page**. When the documents don't contain the answer, the assistant says so instead of guessing.

![Demo](docs/demo.gif)

## Why

Engineers spend a lot of time searching long specifications for one value or one rule. This project shows how retrieval-augmented generation (RAG) can make that information searchable in plain language while keeping answers traceable to the original page.

## Features

- **PDF ingestion:** text and tables are parsed with PyMuPDF (tables kept as Markdown), split into overlapping chunks and stored with source and page metadata.
- **Vector search:** embeddings are stored in ChromaDB with cosine similarity.
- **Grounded answers:** the prompt allows only the retrieved sources, requires `[n]` citations and tells the model to say when the answer isn't in the documents.
- **Swappable LLM providers:** Azure OpenAI, OpenAI or a local Ollama model, chosen in configuration with no code changes. A deterministic fake provider is used for tests and CI.
- **REST API and web UI:** a FastAPI service with OpenAPI docs at `/docs` and a simple upload-and-ask page at `/`.
- **Observability:** JSON logs record the question, model, latency, token usage and retrieval scores for every query.
- **Evaluation:** a hand-written question set measures hit rate@k, MRR, groundedness and correct "not found" answers.
- **Production setup:** Docker image, docker-compose stack with Ollama, GitHub Actions CI (lint, tests on Python 3.11 and 3.12, Docker build) and a deploy workflow for Azure App Service.

## Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> P[PyMuPDF parser<br/>text + tables]
    P --> C[Chunker<br/>source, page]
    C --> E[Embeddings<br/>Azure OpenAI / Ollama]
    E --> V[(ChromaDB)]
    Q[Question] --> QE[Embed query]
    QE --> V
    V -->|top-k chunks| PR[Grounded prompt<br/>numbered sources]
    PR --> L[LLM<br/>Azure OpenAI / Ollama]
    L --> A[Answer + citations]
```

| Module | Responsibility |
|---|---|
| `app/ingest.py` | PDF parsing (text and tables), chunking with metadata |
| `app/store.py` | ChromaDB wrapper: upsert, delete by source, similarity search |
| `app/providers.py` | Chat and embedding providers: Azure OpenAI, OpenAI, Ollama, fake |
| `app/rag.py` | Retrieval → prompt → answer with citations, plus structured logging |
| `app/main.py` | FastAPI app and endpoints |
| `eval/evaluate.py` | Retrieval and answer-quality evaluation |

## Quick start

### Option A: local with Ollama (free, no API key)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
copy .env.example .env           # macOS/Linux: cp .env.example .env

ollama pull mistral
ollama pull nomic-embed-text

uvicorn app.main:app --reload
```

Open http://localhost:8000, upload `docs/sample_datasheet.pdf` (a fictional datasheet) and ask *"When should the fine filters be replaced?"*.

### Option B: Azure OpenAI

Create two deployments in Azure OpenAI, one chat model (e.g. `gpt-4o-mini`) and one embedding model (e.g. `text-embedding-3-small`). Then set these in `.env`:

```env
LLM_PROVIDER=azure
EMBEDDING_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=...
```

Run `uvicorn app.main:app` as above. If you switch the embedding provider later, re-ingest your documents, because vectors from different models can't be mixed.

### Option C: Docker

```bash
docker compose up -d --build
docker compose exec ollama ollama pull mistral
docker compose exec ollama ollama pull nomic-embed-text
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Status, active providers, number of indexed chunks |
| `GET` | `/documents` | Indexed document names |
| `POST` | `/documents` | Upload a PDF (`multipart/form-data`, field `file`); re-uploading replaces it |
| `DELETE` | `/documents/{name}` | Remove a document from the index |
| `POST` | `/ask` | `{"question": "...", "top_k": 5}` → answer, citations, latency, tokens |

```bash
curl -F file=@docs/sample_datasheet.pdf http://localhost:8000/documents
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d "{\"question\": \"What is the maximum coolant inlet temperature?\"}"
```

There's also a command line interface:

```bash
python -m app.cli ingest docs/
python -m app.cli ask "How often is the standby pump tested?"
```

## Evaluation

`eval/questions.jsonl` holds questions with the page where each answer lives, plus one question the documents can't answer.

```bash
python -m app.cli ingest docs/
python -m eval.evaluate --top-k 3
```

| Setup | hit_rate@3 | MRR | grounded | abstain_ok | avg latency |
|---|---|---|---|---|---|
| Azure OpenAI (gpt-4o-mini + text-embedding-3-small) | _run and fill in_ | | | | |
| Ollama (mistral + nomic-embed-text) | _run and fill in_ | | | | |

- **hit_rate@k:** the correct page is in the top-k retrieved chunks.
- **MRR:** mean reciprocal rank of the correct page.
- **grounded:** share of answer sentences whose content words appear in the retrieved sources. This is a cheap faithfulness check, not an LLM judge.
- **abstain_ok:** for unanswerable questions, the assistant says it couldn't find the answer.

## Tests and CI

```bash
pytest            # 15 tests, no network or API keys needed (fake providers)
ruff check .
```

GitHub Actions runs lint and tests on Python 3.11 and 3.12, then builds the Docker image on every push and pull request.

## Deploy to Azure App Service

1. Create a **Web App for Containers** (Linux) and set the app settings: `WEBSITES_PORT=8000`, `LLM_PROVIDER=azure`, `EMBEDDING_PROVIDER=azure` and the `AZURE_OPENAI_*` values.
2. Add the repository secrets `AZURE_WEBAPP_NAME` and `AZURE_WEBAPP_PUBLISH_PROFILE`. The publish profile is downloaded from the Web App's overview page.
3. Make the GitHub Container Registry package public, or add registry credentials to the Web App.
4. Run **Actions → Deploy to Azure App Service → Run workflow**.

The Chroma index is stored in the container. For persistence, mount Azure Files at `/data`.

## Limitations and next steps

- Scanned PDFs need OCR first (e.g. Tesseract or Azure AI Document Intelligence).
- Add hybrid search (BM25 + vectors) and a re-ranker for better retrieval on part numbers and codes.
- Use an LLM-as-judge for faithfulness on a larger question set.
- Link entities such as equipment, parameters and standards across documents into a knowledge graph.

## License

MIT
