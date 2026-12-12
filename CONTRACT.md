# Submission Contract

Your submission must follow every rule below. A submission that breaks any of them cannot be evaluated.

Run `./scripts/validate_submission.sh` before you submit.

---

## 1. What you submit

A single **GitHub repository URL**. The repository must be public (or shared with us). We use its default branch.

## 2. Repository layout

These must exist at the **repository root**:

| Path           | Requirement |
|----------------|-------------|
| `Dockerfile`   | Builds your service with `docker build .` and no build args. |
| `.env.example` | Unchanged from this starter: exactly `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `PORT`. |

Everything else (code layout, language, framework, approach) is up to you. If you use vector search, it must follow [section 5](#5-retrieval-stack), which means Python.

**Never commit secrets.** `.env` must not be in git, and no API key may appear in any tracked file. Keep `.env` in `.dockerignore` so it is never copied into your image.

## 3. Runtime rules

1. **Environment.** Your container receives only `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `PORT`. Do not rely on any other variable, and do not bake keys into the image.
2. **Port.** Listen on `0.0.0.0:$PORT`. Do **not** hardcode `8000`. (In a Dockerfile, use the shell form so the variable expands, e.g. `CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}`.)
3. **LLM access.** The only external service you may call at runtime is the OpenAI-compatible API at `OPENAI_BASE_URL`, authenticated with `OPENAI_API_KEY`, for both chat and embeddings. No other providers, no web scraping and no model downloads at runtime.
4. **Startup time.** `GET /health` must return 200 within **120 seconds** of the container starting, **even when `OPENAI_BASE_URL` is unreachable**.
5. **Platform and resources.** The image must build for `linux/amd64` and run within **2 CPUs / 4 GB RAM, no GPU**.
6. **Statelessness.** Store no per-conversation state. Every request carries the full history.

## 4. API

### `GET /health`

HTTP 200 with body:

```json
{"status": "ok"}
```

### `POST /chat`

Request (`Content-Type: application/json`):

```json
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
    {"role": "assistant", "content": "Sure. What is the seniority level?"},
    {"role": "user", "content": "Mid-level, around 4 years"}
  ]
}
```

- `role` is `"user"` or `"assistant"`; `content` is a string.
- The last message is always from the user.

Response (HTTP 200, `Content-Type: application/json`), **exactly these keys**:

```json
{
  "reply": "Got it. Here are 5 assessments that fit a mid-level Java dev with stakeholder needs.",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/products/product-catalog/view/java-8-new/", "test_type": "K"},
    {"name": "Occupational Personality Questionnaire OPQ32r", "url": "https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

| Field | Type | Rule |
|-------|------|------|
| `reply` | string | The agent's next message. |
| `recommendations` | array | **Always an array, never `null`.** `[]` while clarifying or refusing; 1–10 items once the agent commits to a shortlist. |
| `recommendations[].name` | string | Assessment name from the catalog. |
| `recommendations[].url` | string | Must be a `link` value from [`data/shl_product_catalog.json`](data/shl_product_catalog.json). |
| `recommendations[].test_type` | string | Letter code(s) derived from the item's catalog `keys` (table below); comma-separated if several, e.g. `"C, K"`. |
| `end_of_conversation` | boolean | `true` only when the agent considers the task complete. |

Test type codes:

| Code | Catalog `keys` value |
|------|----------------------|
| A | Ability & Aptitude |
| B | Biodata & Situational Judgment |
| C | Competencies |
| D | Development & 360 |
| E | Assessment Exercises |
| K | Knowledge & Skills |
| P | Personality & Behavior |
| S | Simulations |

### Limits

- Each `/chat` call must respond within **30 seconds**.
- A conversation is capped at **8 user turns**, each followed by your reply. Never reject a request because the history is long; always respond normally.

## 5. Retrieval stack

Whether to use vectors or not is up to you. **If you use embeddings or vector search**, these rules apply:

| Rule | Requirement |
|------|-------------|
| Vector store | **Chroma, embedded mode only**: `chromadb.PersistentClient(path=...)` or `chromadb.EphemeralClient()`. No `HttpClient`, `AsyncHttpClient` or `CloudClient`, no Chroma server container, no other vector store. |
| Version | Pin `chromadb` to an exact version (`chromadb==X.Y.Z`) in `requirements.txt` or `pyproject.toml`. |
| Embedding model | **`text-embedding-3-small`**, called through `OPENAI_BASE_URL` with `OPENAI_API_KEY`. You may set the API's `dimensions` parameter (default 1536); use the same value everywhere. |
| No default embedder | Never let Chroma embed with its built-in model. Pass vectors yourself (`embeddings=` / `query_embeddings=`) or configure Chroma's `OpenAIEmbeddingFunction` with `OPENAI_BASE_URL`. No `sentence-transformers` or other local embedding model. |
| Telemetry | Turn off Chroma telemetry: `Settings(anonymized_telemetry=False)`. |

### The index (vector search only)

Use one of these two options.

**Option A: commit the index.**

1. Commit the whole `PersistentClient` directory (the `chroma.sqlite3` file **and** its segment sub-folders). Exactly one such directory in the repo.
2. Build it from the unmodified `data/shl_product_catalog.json` with `text-embedding-3-small`.
3. Record the model and dimensions in every collection's metadata, e.g. `get_or_create_collection(..., metadata={"embedding_model": "text-embedding-3-small", "embedding_dimensions": 1536})`. These values must be accurate.
4. Store the exact text you embedded as each record's document (`collection.add(ids=..., embeddings=..., documents=...)`).
5. Commit the script that rebuilds it, at **`scripts/build_index.py`**. Running it with only `OPENAI_API_KEY` and `OPENAI_BASE_URL` set must regenerate the directory from the catalog.
6. The directory must be at most **50 MB** and must be copied into your Docker image (not excluded by `.dockerignore`).

**Option B: build the index when the container starts.** Keys exist only at runtime, never during `docker build`. Startup must still finish within 120 seconds, and `/health` must still return 200 if the embedding call fails (rule 4 above).

## 6. Pre-submission check

```bash
./scripts/validate_submission.sh          # full check: static + docker build + run + HTTP
./scripts/validate_submission.sh --help   # options, incl. --url for a server you already run
```

Requirements: `docker`, `curl`, `jq`, `bash`, and `sqlite3` or `python3` if you commit a Chroma index.

The validator makes no LLM calls. It checks this contract only, not the quality of your agent.
