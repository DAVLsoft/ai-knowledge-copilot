# AI Knowledge Copilot

Backend service built with **FastAPI**, **PostgreSQL** and **Docker**. Dependencies are managed with **uv**.

This README explains how the project is organised and how to work with it day to day. If you are new to the project, read it top to bottom once.

## Table of contents

1. [Tech stack](#tech-stack)
2. [Quick start (Docker)](#quick-start-docker)
3. [Local development (without Docker for the app)](#local-development)
4. [Project structure](#project-structure)
5. [How a request flows through the code](#how-a-request-flows-through-the-code)
6. [Configuration](#configuration)
7. [Database and migrations](#database-and-migrations)
8. [Code quality: ruff, mypy, pre-commit](#code-quality)
9. [Tests](#tests)
10. [AI/RAG service](#airag-service)
11. [CI (GitHub Actions)](#ci-github-actions)
11. [Docker setup explained](#docker-setup-explained)
13. [How to add a new feature](#how-to-add-a-new-feature)
14. [Troubleshooting](#troubleshooting)

---

## Tech stack

| Tool | What it is used for |
|------|---------------------|
| Python 3.13 | Language |
| FastAPI | Web framework (HTTP API, auto-generated docs) |
| PostgreSQL 18 + pgvector | Database & vector similarity search (HNSW index) |
| SQLAlchemy 2 (async) + asyncpg | Talking to the database from Python |
| Alembic | Database migrations (versioned schema changes) |
| Pydantic / pydantic-settings | Data validation and configuration |
| uv | Package and virtualenv manager (replaces pip/poetry) |
| ruff | Linter and code formatter |
| mypy | Static type checker (strict mode) |
| pre-commit | Runs checks automatically before each commit |
| pytest | Tests |
| Docker / Docker Compose | Running the app and database the same way everywhere |

---

## Quick start (Docker)

You need: [Docker](https://docs.docker.com/engine/install/) with the Compose plugin.

```bash
# 1. Create your local settings file and CHANGE the password inside
cp .env.example .env

# 2. Build and start everything (database + migrations + app)
docker compose up -d --build

# 3. Check that it works
curl http://localhost:8000/api/v1/health
```

Then open:

- Swagger UI (interactive docs): <http://localhost:8000/docs>
- OpenAPI schema: <http://localhost:8000/api/v1/openapi.json>

Useful commands:

```bash
docker compose logs -f app     # follow app logs
docker compose ps              # status of containers
docker compose down            # stop everything (data is kept)
docker compose down -v         # stop AND delete the database data
```

---

## Local development

Use this when you want to run the app on your machine (e.g. from PyCharm) with hot reload, while the database runs in Docker.

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/) and Docker.

```bash
# 1. Install dependencies into .venv (uv also installs the right Python)
uv sync

# 2. Create the settings file (POSTGRES_HOST=localhost is already set in the example)
cp .env.example .env

# 3. Start only the database
docker compose up -d db

# 4. Apply migrations
uv run alembic upgrade head

# 5. Run the app with auto-reload
uv run uvicorn app.main:app --reload
```

The app is now at <http://localhost:8000>.

**PyCharm:** set the project interpreter to `.venv/bin/python` (Settings → Python Interpreter → Add → Existing).

**Install the git hooks once** (see [Code quality](#code-quality)):

```bash
uv run pre-commit install
```

> Never use `pip install`. Add packages with `uv add <package>` (or `uv add --dev <package>` for dev tools). This updates `pyproject.toml` and `uv.lock`; commit both.

---

## Project structure

```
.
├── app/                        # All application code
│   ├── main.py                 # Creates the FastAPI app (entry point)
│   ├── core/
│   │   └── config.py           # Settings read from environment variables
│   ├── db/
│   │   ├── base.py             # SQLAlchemy Base class, naming rules, TimestampMixin
│   │   └── session.py          # Database engine and session factory
│   ├── models/                 # SQLAlchemy models = database tables
│   │   └── user.py
│   ├── schemas/                # Pydantic models = request/response shapes
│   │   ├── user.py
│   │   └── health.py
│   ├── services/               # Business logic and database queries
│   │   └── user.py
│   └── api/
│       ├── deps.py             # Shared FastAPI dependencies (e.g. DB session)
│       └── v1/
│           ├── router.py       # Collects all v1 endpoints
│           └── endpoints/      # HTTP handlers (thin layer)
│               ├── health.py
│               └── users.py
├── alembic/                    # Migrations
│   ├── env.py                  # Connects Alembic to our settings and models
│   └── versions/               # One file per migration
├── tests/                      # pytest tests
├── Dockerfile                  # How to build the app image
├── docker-compose.yml          # How to run app + database together
├── pyproject.toml              # Dependencies and tool settings (ruff, mypy, pytest)
├── uv.lock                     # Exact dependency versions (always commit it)
├── .env.example                # Template for your local .env
├── .pre-commit-config.yaml     # Checks that run before each commit
└── .github/workflows/ci.yml    # Checks that run on every Pull Request
```

### Models vs schemas — an important difference

| | `models/` (SQLAlchemy) | `schemas/` (Pydantic) |
|---|---|---|
| Describes | A **database table** | The **JSON** the API accepts/returns |
| Example | `User` with `id`, `email`, ... | `UserCreate` (input), `UserRead` (output) |

They are kept separate on purpose: you never want to expose every database column (e.g. a password hash) just because it exists in the table.

---

## How a request flows through the code

Example: `POST /api/v1/users` with `{"email": "a@example.com"}`.

```
HTTP request
   │
   ▼
app/api/v1/endpoints/users.py     ← 1. endpoint: validates JSON into UserCreate (schema),
   │                                   gets a DB session via dependency injection
   ▼
app/services/user.py              ← 2. service: business logic + database queries
   │
   ▼
app/models/user.py + PostgreSQL   ← 3. model: row is inserted into the "users" table
   │
   ▼
app/schemas/user.py (UserRead)    ← 4. response is converted to JSON using the schema
```

Rules of thumb:

- **Endpoints stay thin.** They translate HTTP ⇄ Python (status codes, errors). No SQL in endpoints.
- **Services contain the logic.** They know nothing about HTTP; they raise Python exceptions (e.g. `UserAlreadyExistsError`), and the endpoint turns them into HTTP errors (`409 Conflict`).
- **Dependencies** (`app/api/deps.py`): `SessionDep` gives each request its own database session, closed automatically afterwards.

### Available endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/health` | Liveness: the app is running |
| GET | `/api/v1/health/db` | Readiness: the app can reach the database (503 if not) |
| POST | `/api/v1/users` | Create a user (409 if the email exists) |
| GET | `/api/v1/users` | List users (`offset`, `limit` query params) |
| GET | `/api/v1/users/{id}` | Get one user (404 if not found) |

---

## Configuration

Application settings come from **environment variables**, defined in [`app/core/config.py`](app/core/config.py). Locally they are loaded from the `.env` file.

| Variable | Description | Default |
|----------|-------------|---------|
| `ENVIRONMENT` | `local`, `staging` or `production` (Swagger UI is disabled in `production`) | `local` |
| `DEBUG` | Enables SQL logging | `false` |
| `BACKEND_CORS_ORIGINS` | JSON list of allowed browser origins | `[]` |
| `FORWARDED_ALLOW_IPS` | Comma-separated proxy addresses or networks whose forwarded headers Uvicorn trusts | Empty in Docker |
| `POSTGRES_HOST` | Database host | `localhost` |
| `POSTGRES_PORT` | Database port | `5432` |
| `POSTGRES_USER` | Database user | **required** |
| `POSTGRES_PASSWORD` | Database password | **required** |
| `POSTGRES_DB` | Database name | **required** |

### RAG & quota/limit defaults

Default values are defined in [`app/core/config.py`](app/core/config.py) and mirrored in [`.env.example`](.env.example):

| Parameter | Description | Default |
|-----------|-------------|---------|
| `CHUNK_SIZE` | Target tokens per document chunk | `256` |
| `CHUNK_OVERLAP` | Overlapping tokens shared between consecutive chunks (`< CHUNK_SIZE`) | `32` |
| `RETRIEVAL_TOP_K` | Maximum deduplicated chunks passed to the LLM per query | `5` |
| `RETRIEVAL_MIN_SIMILARITY` | Minimum cosine similarity in `[0, 1]` required for retrieval | `0.55` |
| `RETRIEVAL_DEDUP_THRESHOLD` | Word 3-gram overlap ratio above which near-identical chunks collapse | `0.9` |
| `RETRIEVAL_CANDIDATE_MULTIPLIER` | Over-fetch factor (`top_k * multiplier`, capped at `200`) before dedup | `4` |
| `EMBEDDING_PROVIDER` | `"gemini"` (requires `GEMINI_API_KEY`) or `"deterministic"` (CI/offline) | `gemini` |
| `GEMINI_EMBEDDING_MODEL` | Gemini embedding model (768-d MRL vectors) | `gemini-embedding-001` |
| `GEMINI_LLM_MODEL` | Gemini model used for grounded answer synthesis | `gemini-3.5-flash-lite` |
| `LLM_TEMPERATURE` | Sampling temperature for grounded answers | `0.1` |
| `LLM_MAX_OUTPUT_TOKENS` | Maximum tokens generated per answer | `1024` |
| `LLM_MAX_HISTORY_MESSAGES` / `LLM_MAX_HISTORY_CHARS` | Recent chat turns and character budget included in prompt | `10` / `6000` |
| `WORKSPACE_MAX_PER_USER` | Maximum workspaces owned by a single user (`409` on exceed) | `3` |
| `MAX_DOCUMENTS_PER_WORKSPACE` | Maximum pending or processed documents per workspace (`409` on exceed) | `10` |
| `MAX_CHATS_PER_WORKSPACE` | Maximum chat sessions per workspace (`409` on exceed) | `10` |
| `MAX_MESSAGES_PER_CHAT` | Maximum persisted messages per chat session (`409` on exceed) | `200` |
| `CHAT_RATE_LIMIT_PER_MINUTE` | Per-user chat requests in a rolling 60-second window (`429` with `Retry-After` on exceed) | `15` |
| `AUTH_RATE_LIMIT_WINDOW_SECONDS` | Fixed-window duration for login, registration, and refresh | `60` |
| `AUTH_LOGIN_RATE_LIMIT` / `AUTH_REGISTER_RATE_LIMIT` / `AUTH_REFRESH_RATE_LIMIT` | Independent per-IP limits for login, registration, and refresh (`429` on exceed) | `5` / `3` / `10` |
| `DOCUMENT_RATE_LIMIT_WINDOW_SECONDS` | Fixed-window duration for document upload and retry | `60` |
| `DOCUMENT_UPLOAD_RATE_LIMIT` / `DOCUMENT_RETRY_RATE_LIMIT` | Independent per-user limits for document upload and retry (`429` on exceed) | `10` / `5` |

A fixed window starts with the first request for that operation and client. The first request after the window expires resets the counter. Chat queries count requests in the last 60 seconds.

Code-enforced payload bounds: maximum document upload size is `10 MB` ([`app/services/document.py`](app/services/document.py)), and maximum chat question length is `4000` characters ([`app/schemas/workspace.py`](app/schemas/workspace.py)).

Important:

- `.env` is in `.gitignore`. **Never commit secrets.** Only `.env.example` (with fake values) is committed.
- Inside Docker Compose, `POSTGRES_HOST` is automatically set to `db` (the name of the database container), so you do not need to change it.
- For direct Docker access, leave `FORWARDED_ALLOW_IPS` empty. When running behind a reverse proxy, set it to the trusted proxy addresses or networks. Docker Compose passes the value from `.env` to Uvicorn.
- If a required variable is missing, the app (and `docker compose`) refuses to start. This is intentional.

---

## Database and migrations

The database schema is **not** created automatically from models. Every schema change goes through an **Alembic migration**: a versioned file that says how to upgrade (and downgrade) the schema. This keeps all environments in sync.

```bash
# Apply all pending migrations
uv run alembic upgrade head

# Roll back the last migration
uv run alembic downgrade -1

# Show current version / history
uv run alembic current
uv run alembic history
```

### Changing the schema (step by step)

1. Edit or add a model in `app/models/`.
2. If it is a new model, import it in `app/models/__init__.py` (so Alembic sees it).
3. Generate a migration:
   ```bash
   uv run alembic revision --autogenerate -m "add documents table"
   ```
4. **Open the generated file in `alembic/versions/` and review it.** Autogenerate is good but not perfect.
5. Apply it: `uv run alembic upgrade head`.
6. Commit the model change **and** the migration file together.

With Docker Compose, migrations run automatically: the `migrate` container applies them before the app starts.

### Cleaning up session and rate-limit records

Run this command periodically from a scheduler. It removes expired or revoked refresh tokens and rate-limit counters older than both fixed windows. Unexpired, unrevoked tokens are retained for refresh-token reuse detection.

```bash
uv run python -m app.services.maintenance
```

---

## Code quality

Three tools keep the code consistent. All are configured in [`pyproject.toml`](pyproject.toml).

```bash
uv run ruff format .      # auto-format code
uv run ruff check . --fix # lint and auto-fix what is possible
uv run mypy               # type-check (strict)
```

- **ruff** — formatter + linter (style, bugs, security hints, import order).
- **mypy (strict)** — checks type hints. In this project **every function must have type annotations**.

### pre-commit

After `uv run pre-commit install`, these checks run automatically on `git commit`. If a hook fails or modifies files, the commit is aborted: review the changes, `git add` them again and commit again.

Run all hooks manually on the whole project:

```bash
uv run pre-commit run --all-files
```

> Do not skip hooks with `--no-verify`. CI runs the same checks and will fail your PR anyway.

---

## Tests

```bash
docker compose up -d db   # integration tests need PostgreSQL
uv run pytest             # everything, with coverage (threshold: 80%)
```

Layout:

| Path | What | Needs |
|------|------|-------|
| `tests/unit/` | pure logic, routes with stubbed dependencies | nothing (a route asking for a DB session fails loudly) |
| `tests/integration/` | real HTTP stack + real PostgreSQL | running PostgreSQL |
| `tests/rag/` | curated sample documents, golden cases, deterministic retrieval & citation grounding | running PostgreSQL |
| `tests/fakes/` | in-memory `FakeStorage` (the AI service uses the deterministic `StubAIService`) | - |

- Markers `unit` / `integration` / `rag` are applied automatically by folder: `pytest -m unit --no-cov`, `pytest tests/integration`, `pytest -m rag --no-cov`.
- Integration tests create a throw-away database `<POSTGRES_DB>_test`, build the schema with the real Alembic migrations and drop it afterwards. Each test runs in a transaction that is rolled back, so tests never see each other's data. The dev database is never touched.
- Safety: the test DB is only created on local hosts (`localhost`, `127.0.0.1`, `db`, `postgres`) and never with `ENVIRONMENT=production`. For a remote server you must opt in with `ALLOW_REMOTE_TEST_DB=1`.
- Storage and the AI/RAG service are replaced in every test automatically (`tests/conftest.py`): the `fake_storage` and `fake_ai` fixtures give each test a fresh `FakeStorage` and `StubAIService`, so no test can reach real files or an LLM. To test error paths set `fake_ai.failure = LLMTimeoutError()`.

### Coverage

`uv run pytest` always measures coverage of `app/`, fails below **80%** and prints a link to the HTML report (`htmlcov/index.html`) at the very end of the output. The link is shown only when the report was regenerated by that run.

### Running a single test / debugging: use `--no-cov`

Coverage is enabled in `addopts`, so a partial run (one file, `-k ...`) covers only a small part of the code and fails the 80% threshold. Add `--no-cov` for such runs:

```bash
uv run pytest tests/unit/test_security.py --no-cov
uv run pytest -k login --no-cov
```

**PyCharm:** `Run | Edit Configurations... | Edit configuration templates... | Python tests | pytest` -> *Additional arguments*: `--no-cov`. Existing run configurations created before that need the same argument (or delete and recreate them). PyCharm's *Run with Coverage* conflicts with `pytest-cov`, so keep `--no-cov` there too and use `uv run pytest` in a terminal for the coverage report. Debugging with coverage enabled also breaks breakpoints, another reason for `--no-cov`.

### Troubleshooting

- `PostgreSQL is not reachable ...` -> `docker compose up -d db` and check `POSTGRES_*` in `.env`. Without a database run `uv run pytest tests/unit --no-cov`.
- `Refusing to create/drop a test database on remote host` -> your `.env` points to a non-local server; see Safety above.

---

## AI/RAG service

Package [`app/services/ai/`](app/services/ai/). Routes depend on the `AIService` protocol through `AIServiceDep` (`app/api/deps.py`) and never on a concrete implementation.

| Module | Content |
|--------|---------|
| `interface.py` | `AIService` protocol: `ingest_document(document_id, workspace_id, file_path, filename) -> IngestionResult` and `ask_workspace(workspace_id, query, chat_history) -> WorkspaceAnswer` |
| `schemas.py` | Pydantic models: `ChatMessage`, `TextChunk` (`DocumentChunk` alias), `SourceCitation`, `IngestionResult`, `WorkspaceAnswer` |
| `extractors.py` | Modular extractors for `.pdf`, `.docx`, `.txt`, and `.md` with encoding fallback, Unicode/whitespace normalization, and `DocumentParsingError` handling |
| `chunker.py` | `RecursiveTextChunker(chunk_size, chunk_overlap)`: token-aware recursive splitter attaching provenance metadata to every `TextChunk` |
| `embeddings.py` | `BatchedEmbeddingService` (batching + exponential backoff retry) with `GeminiEmbeddingProvider` (`gemini-embedding-001`, 768-d MRL) and offline `DeterministicEmbeddingProvider` |
| `retrieval.py` | `WorkspaceRetriever`: `MATERIALIZED` CTE pre-filtering by `workspace_id` before cosine distance ranking, `min_similarity` threshold, and 3-gram overlap deduplication |
| `prompting.py` | `assemble_grounded_prompt`, `bound_chat_history`, and `resolve_grounded_answer` filtering fabricated/invalid citation indices |
| `llm.py` | `GeminiLLMProvider` (structured JSON grounded answers, retries, rate-limit/timeout mapping) and offline `DeterministicLLMProvider` |
| `service.py` | `PgVectorAIService`: transactional chunk & vector persistence in `document_chunks` and workspace-scoped RAG generation |
| `exceptions.py` | `AIConfigurationError` (503), `DocumentParsingError` (422), `EmbeddingServiceError` (502), `LLMGenerationError` (502), `LLMRateLimitError` (429), `LLMTimeoutError` (504); all inherit from `AIServiceError` |
| `stub.py` | `StubAIService`: lightweight in-memory test double used by default in unit/unrelated route tests |

The errors are handled by the global exception handler, so routes need no `try/except`:

```python
@router.post("/workspaces/{workspace_id}/chat", response_model=WorkspaceAnswer)
async def chat(workspace_id: UUID, body: ChatRequest, ai: AIServiceDep) -> WorkspaceAnswer:
    return await ai.ask_workspace(
        workspace_id=workspace_id, query=body.query, chat_history=body.chat_history
    )
```

How the stub behaves:

- `ingest_document` accepts `.txt`, `.md`, `.pdf`, and `.docx`. It extracts normalized text (with encoding fallback for text files and 1-based page numbers for PDFs) and splits it with `RecursiveTextChunker` (`chunk_size` + `chunk_overlap` in tokens). A missing, empty, password-protected, corrupted or unsupported file raises `DocumentParsingError`. Re-ingesting the same `document_id` replaces its chunks.
- `ask_workspace` ranks the chunks of that workspace only, by word overlap with the query, and returns up to 3 `SourceCitation`s plus a deterministic summary answer. The same input always gives the same output.
- The index lives in process memory: it is lost on restart and is not shared between workers.

Set `EMBEDDING_PROVIDER=gemini` and `GEMINI_API_KEY=...` in `.env` to use Google Gemini (`gemini-embedding-001`, 768 dimensions); keep `EMBEDDING_PROVIDER=deterministic` for offline local development without an API key.

---

## CI (GitHub Actions)

File: [`.github/workflows/ci.yml`](.github/workflows/ci.yml). It runs on **every Pull Request** (and on pushes to `main` and `develop`):

1. Install `uv` (with cache) and the locked dependencies
2. `ruff format --check`
3. `ruff check`
4. `mypy`
5. `pytest` against a PostgreSQL service container (with the 80% coverage gate)
6. Coverage summary table and a link to the downloadable HTML report (`coverage-html` artifact) on the run's *Summary* page; this runs even when tests or the coverage gate fail

A PR can only be merged when all steps are green. To avoid surprises, run the same commands locally (or just rely on pre-commit).

> If CI fails with a lock-file error, you changed `pyproject.toml` but did not update `uv.lock`. Run `uv lock` and commit it.

---

## Docker setup explained

### `Dockerfile` (multi-stage)

1. **builder** stage: installs `uv` and all production dependencies. Dependencies are installed in a separate layer first, so Docker re-uses the cache when only your code changes (fast rebuilds).
2. **runtime** stage: a clean, small Python image that only receives the ready `.venv` and the code. It has no `uv` or build tools and runs as a **non-root user** (safer).

### `docker-compose.yml` (three services)

```
db  ──(healthy)──▶  migrate  ──(finished OK)──▶  app
```

| Service | Role |
|---------|------|
| `db` | PostgreSQL. Has a healthcheck (`pg_isready`), data is stored in the `pgdata` volume |
| `migrate` | Runs `alembic upgrade head` once, then exits |
| `app` | The FastAPI server. Starts only after the DB is healthy **and** migrations succeeded |

So the app never starts against an unready or outdated database.

The database port is published only on `127.0.0.1`, so it is reachable from your machine but not from the network.


---

## How to add a new feature

Example: a `Document` resource. Follow the same order as the request flow:

1. **Model** — `app/models/document.py`; import it in `app/models/__init__.py`.
2. **Migration** — `uv run alembic revision --autogenerate -m "add documents"`, review, `upgrade head`.
3. **Schemas** — `app/schemas/document.py` (`DocumentCreate`, `DocumentRead`).
4. **Service** — `app/services/document.py` (queries and logic).
5. **Endpoints** — `app/api/v1/endpoints/documents.py` with an `APIRouter`.
6. **Register the router** — add `api_router.include_router(documents.router)` in `app/api/v1/router.py`.
7. **Tests** — add tests in `tests/`.
8. Run `uv run pre-commit run --all-files` and `uv run pytest`, then open a PR.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `docker compose` says `POSTGRES_USER is not set` | You forgot `cp .env.example .env` |
| `Connection refused` when running locally | The DB is not running: `docker compose up -d db`. Check `POSTGRES_HOST=localhost` in `.env` |
| `port is already allocated` (5432 or 8000) | Another service uses it. Stop it or change `POSTGRES_PORT` in `.env` |
| `relation "users" does not exist` | Migrations were not applied: `uv run alembic upgrade head` |
| Changed `.env` password but DB still uses the old one | The volume keeps the old data: `docker compose down -v` (**deletes DB data**) and start again |
| mypy errors after adding a library | Add the library's type stubs (`uv add --dev types-<name>`) or check its docs |
| Commit rejected by pre-commit | Read the output, fix the issue (or `git add` the auto-fixed files) and commit again |
| `uv: command not found` | Install uv: <https://docs.astral.sh/uv/getting-started/installation/> |
