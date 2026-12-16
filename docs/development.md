# Development

Local workflow for working on the backend and frontend outside Docker. For the containerized stack see [deployment.md](deployment.md).

## Toolchain

- Python dependencies are managed **only** with Astral `uv` ([`pyproject.toml`](../backend/pyproject.toml) + `uv.lock`). Do not install with global `pip`. `torch`/`torchvision` are routed to the CPU-only PyTorch index (see `[tool.uv.sources]`) to avoid multi-GB CUDA wheels.
- Frontend uses npm; scripts are defined in [`frontend/package.json`](../frontend/package.json).
- Required versions are pinned by `requires-python` in `pyproject.toml` and by the base images in the [`Dockerfile`](../Dockerfile).

## Run locally

Start Qdrant first:
```bash
docker compose up -d qdrant                       # vector DB only
```

### Option A: Local CPU execution (Default)
By default, `uv sync` installs the lightweight CPU PyTorch wheels configured in `pyproject.toml`.

```bash
# terminal 1 — backend (CPU mode)
cd backend
uv sync --frozen
uv run uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000

# terminal 2 — frontend (http://localhost:5173)
cd frontend
npm ci
npm run dev
```

### Option B: Local NVIDIA GPU execution (CUDA)
If developing on an NVIDIA GPU workstation/laptop and wishing to run with CUDA acceleration locally outside Docker:

```bash
cd backend
uv sync --frozen

# Install CUDA 12.6 PyTorch and ONNX Runtime GPU wheels into .venv:
uv pip install --reinstall-package torch --reinstall-package torchvision \
  --index-url https://download.pytorch.org/whl/cu126 \
  "torch>=2.4.0" "torchvision>=0.19.0"
uv pip uninstall onnxruntime
uv pip install "onnxruntime-gpu==1.20.0"

# Launch backend with auto-detection (resolves to cuda):
uv run uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

The backend automatically detects CUDA and logs:
```
INFO: BGE-M3 model initialized on device 'cuda' (fp16=True, sparse_mode=bge_m3)
```

The Vite dev server proxies `/api` to the backend ([`vite.config.ts`](../frontend/vite.config.ts)). Running `npm run build` produces `frontend/dist/`, which FastAPI serves at `/` on next startup — so a single backend process can serve the full app.

## Configuration

Settings are loaded by [`src/config.py`](../backend/src/config.py) (`load_settings`) from [`backend/config.yaml`](../backend/config.yaml); that file is the reference for available keys and defaults. Relative paths in it resolve against `backend/`.

**Precedence (highest first)**

1. Per-request `provider` / `model` sent by the chat UI (LLM only) or per-upload `prefer_fast_path` / `approval_mode` query params.
2. Persisted `WorkspaceSettings` in SQLite (`GET/PATCH /api/v1/settings`, synced into runtime `Settings` on startup and on live save).
3. Environment variables.
4. `config.yaml` — for the LLM, `llm.providers.<name>` supplies the default model/base URL when a non-default provider is selected.

**Secrets & LLM API Keys** go in `backend/.env` (start from [`.env.example`](../backend/.env.example)) or can be configured directly from the Web UI under **Workspace Settings → Ingestion & AI Defaults**. Values that look like template placeholders (e.g. starting with `your-` or containing control characters/whitespace) are rejected or treated as unset. Never commit real keys.

**LLM Credential Resolution Precedence**:
1. **UI-configured API Key** in SQLite `WorkspaceSettings` (`llm_api_keys`), configurable and verifiable via `SettingsModal.tsx`.
2. **Environment variables** in `backend/.env` (or, for desktop installs, `%LOCALAPPDATA%\SecondBrain\config\.env`) / `os.environ` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, or `LLM_API_KEY` with fallback to `OPENAI_API_KEY`/`DEEPSEEK_API_KEY` for OpenAI-compatible endpoints).
3. **None**: Proactive warning alerts appear on the Workspace Header, Settings Tab 3, and Chat Composer until a valid key is provided. Key verification can be tested live bounded by a 5-second ping via `POST /api/v1/settings/verify-key`. Clearing a UI key immediately restores fallback to `backend/.env`.

**Environment variables read by the code**

| Variable | Effect |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY` | Provider credentials |
| `LLM_API_KEY` | Credential for OpenAI-compatible endpoints (falls back to the OpenAI/DeepSeek key) |
| `LLM_PROVIDER`, `LLM_MODEL_NAME`, `LLM_BASE_URL` | Override `llm.provider`, `llm.model_name`, `llm.base_url` |
| `SECOND_BRAIN_DESKTOP_HOME`, `SECOND_BRAIN_APP_DIR` | Windows desktop mode: per-user data root (default `%LOCALAPPDATA%\SecondBrain`) and install root; set for the backend child by `SidecarSupervisor` so API routes and `.env` fallback resolve the same paths |
| `SECOND_BRAIN_DESKTOP_TOKEN` | Per-launch loopback auth token enforcing `sb_desktop_session` / `X-Desktop-Token` on `/api/*` in desktop mode (unset in Docker/pytest) |
| `SECOND_BRAIN_LICENSE_ENFORCED`, `SECOND_BRAIN_LICENSE_PUBLIC_KEY`, `SECOND_BRAIN_LICENSE_SERVER_URL`, `SECOND_BRAIN_LICENSE_ISSUANCE_MODE`, `SECOND_BRAIN_PURCHASE_URL` | Desktop Ed25519 licensing enforcement toggle, public key override, license API URL, issuance mode (`manual` by default), and optional checkout link; the purchase URL is ignored unless issuance mode is explicitly `automated` (unset/unrestricted in Docker) |
| `CONFIG_PATH` | Alternate `config.yaml` location |
| `QDRANT_URL` | Qdrant endpoint; `:memory:` runs an in-process instance |
| `DATA_DIR`, `DB_DIR`, `FRONTEND_DIST_DIR` | Override `storage.*` paths |
| `EMBEDDING_DEVICE` | Compute device for embeddings: `auto` (default), `cuda`, or `cpu` |
| `EMBEDDING_FP16` | Whether to load embedding model in fp16 on CUDA: `true` (default) or `false` |
| `EMBEDDING_SPARSE_MODE` | Sparse representation mode: `auto` (default, `bge_m3` on CUDA, `bm25` on CPU), `bge_m3`, or `bm25` |
| `EMBEDDING_MAX_LENGTH` | Maximum token sequence length for BGE-M3 (default: `8192`) |
| `INGESTION_DEVICE` | Compute device for Docling layout parser: `auto` (default), `cuda`, or `cpu` |
| `HF_HOME`, `TORCH_HOME`, `FASTEMBED_CACHE_PATH` | Model cache locations |
| `RAPIDOCR_MODEL_DIR` | Persistent directory for CPU `RapidOCR` ONNX models used on exploded-SHX CAD pages (defaults to package cache when unset) |
| `INGESTION_USE_PROCESS_POOL` | `false` runs parse/chunk in a thread instead of the spawn pool |
| `INGESTION_WORKER_IDLE_TIMEOUT_SEC` | Inactivity window in seconds before automatically shutting down the Docling/RapidOCR worker process (default: `60`, `0` to disable) |
| `INGESTION_WORKER_MAX_TASKS` | Max completed documents before recycling the worker pool between batches (default: `0` = disabled) |
| `INGESTION_CLEAR_CUDA_CACHE` | Whether to flush PyTorch CUDA scratchpad cache (`release_cuda_cache()`) after document indexing (default: `true`) |
| `LAYA_MODEL_NAME` | Model name for local multilingual domain classification (default: `convaiinnovations/laya-multilingual`) |
| `INGESTION_ENABLE_LLM_CLASSIFICATION_FALLBACK` | Whether to fall back to LLM for classification if confidence is below threshold (default: `true`) |
| `INGESTION_HIGH_CONFIDENCE_THRESHOLD` | Confidence cutoff to bypass human approval under `auto_high_confidence` (default: `0.85`) |
| `PREFER_FAST_PDF` *(legacy alias: `PREFER_PYMUPDF4LLM`)* | `true` uses `pdfium_fast` (`pypdfium2`) for PDFs instead of Docling |
| `FLASHRANK_ALLOW_DOWNLOAD` | `true` lets FlashRank download its model into `data/models/flashrank`. **If the model is not cached and this is unset, FlashRank is silently skipped** and a lexical-overlap heuristic ranks candidates instead (see `_lexical_overlap_score` in [`reranker.py`](../backend/src/rag/reranker.py)). |

To find every variable the backend reads: `rg "environ" backend/src`.

Supported LLM provider names and aliases are defined in [`src/core/credentials.py`](../backend/src/core/credentials.py) (re-exported by [`src/rag/llm.py`](../backend/src/rag/llm.py): `_SUPPORTED_INIT_PROVIDERS`, `_OPENAI_COMPATIBLE_PROVIDERS`); any provider with a `base_url` is routed through the OpenAI-compatible client.

## Batch ingestion (CLI)

Besides the upload dropzone, a file or folder can be ingested from the command line. Options are defined in [`src/ingestion/cli.py`](../backend/src/ingestion/cli.py):

```bash
cd backend
uv run python -m src.ingestion.cli <path> [--force] [--approval-mode {review_all,auto_high_confidence,auto_all}]
uv run python -m src.ingestion.cli --help
```

`--stub-embedder --in-memory-qdrant --no-pool` gives an offline dry run with no model downloads.

## Tests

Tests live in [`backend/tests/`](../backend/tests/); shared fixtures (generated PDF/DOCX/XLSX/PPTX samples, stub embedder, fake LLM, in-memory Qdrant) are in [`conftest.py`](../backend/tests/conftest.py).

| Tier | Command | Needs |
|---|---|---|
| Offline (default) | `cd backend && uv run pytest` | Nothing — no network, no API keys |
| Live acceptance | `cd backend && uv run pytest -m live` | Running Qdrant (`QDRANT_URL`), downloaded `bge-m3` and FlashRank models, a valid LLM key |

The default run excludes `live` via `addopts` in `pyproject.toml`. Why two tiers: real embeddings need a ~2 GB download and real LLM calls cost money and are non-deterministic, so every change gets a fast deterministic gate while live tests verify the real integrations on purpose. Do not replace a failing live integration with a stub to make it pass.

### Concurrency & Resilience Testing

To validate worker self-healing, fast-path heuristics, pre-upsert relational barriers, compensating rollbacks, and multi-file batch torture runs:

```bash
cd backend
uv run pytest tests/unit/test_batch_resilience.py tests/integration/test_concurrency_stress.py -v
# On Windows host with Application Control policy:
.\.venv\Scripts\python.exe -m pytest --noconftest tests/unit/test_batch_resilience.py tests/integration/test_concurrency_stress.py -v
```

- [`tests/unit/test_batch_resilience.py`](../backend/tests/unit/test_batch_resilience.py): Unit tests for `BrokenProcessPool` worker crash recovery, pre-upsert SQLite existence barriers, compensating Qdrant rollback on partial failure, in-flight cancellation flags, PDFium (`pdfium_fast`) digital vs scanned fast-path heuristics, retry chunk/point pre-purge invariance, and concurrent duplicate upload `IntegrityError` race handling.
- [`tests/integration/test_concurrency_stress.py`](../backend/tests/integration/test_concurrency_stress.py): 25-file batch concurrency torture test (10 digital PDFs, 5 notes, 5 duplicate uploads, 3 poison files, and 2 in-flight deletions). Asserts zero deadlocks, zero orphan vectors, and 100% data consistency.


### Ingestion Modes & Performance Benchmark Testing

To validate user-controlled ingestion modes (`prefer_fast_path`), auto-upgrades on duplicate uploads, downgrade guards, engine-aware checkpoint invalidation, transparent Docling failover diagnostics, and $O(1)$ zero-disk-I/O listing latency (< 20ms):

```bash
cd backend
uv run pytest tests/test_ingestion_modes.py tests/test_listing_performance.py tests/test_document_schema.py -v
```

- [`tests/test_ingestion_modes.py`](../backend/tests/test_ingestion_modes.py): Complete routing test matrix for `prefer_fast_path` (`True`, `False`, `None`), duplicate-upload GPU upgrades, concurrency CAS in-flight coalescing, downgrade protections, zero-orphan vector purge, and mocked Docling failover to PDFium (`pdfium_fast`).
- [`tests/test_listing_performance.py`](../backend/tests/test_listing_performance.py): Listing performance benchmark verifying 100 mock documents execute `GET /api/v1/documents` in < 20ms with 0 filesystem reads to `data/parsed/`.
- [`tests/test_document_schema.py`](../backend/tests/test_document_schema.py): SQLModel schema, serialization, and idempotent `init_db()` column migration tests.

### RAG Graph & Multi-Turn Conversational Testing

To validate conversational Corrective RAG routing, query rewriting, reranking, grading, and multi-turn citation persistence:

```bash
uv run --directory backend pytest tests/test_rag_graph.py tests/test_api_routes.py -v
```

- [`tests/test_rag_graph.py`](../backend/tests/test_rag_graph.py): Tests the CRAG state graph, hybrid retrieval, fallback notices, and multi-turn `AIMessage.additional_kwargs["citations"]` checkpoint persistence.
- [`tests/test_api_routes.py`](../backend/tests/test_api_routes.py): Integration tests for chat SSE streaming, thread persistence, and multi-turn citation retrieval via `GET /api/v1/chat/threads/{thread_id}`.

### Multi-Domain Knowledge Organization & Federated CRAG Testing

To validate relational taxonomy schemas, local multilingual Laya classification, human-in-the-loop approval state machines, contextual prefixing, federated scatter-gather retrieval, calibrated RRF, and epistemic synthesis:

```bash
cd backend
uv run pytest tests/test_multidomain_schema.py tests/test_laya_classifier_and_approval.py tests/test_multidomain_crag.py -v
```

- [`tests/test_multidomain_schema.py`](../backend/tests/test_multidomain_schema.py): SQLModel relational schema, SQLite idempotent taxonomy seeding (`DomainRegistry`, `SubdomainRegistry`, `DomainLexicon`), and Qdrant domain/subdomain payload indexing and backfill.
- [`tests/test_laya_classifier_and_approval.py`](../backend/tests/test_laya_classifier_and_approval.py): `LayaDomainClassifier` multilingual predictions (EN/VI), confidence scoring, Stage 1b `awaiting_approval` state machine, 3-mode approval routing (`review_all`, `auto_high_confidence`, `auto_all`), zero-starvation semaphore release, and approval REST API endpoints.
- [`tests/test_multidomain_crag.py`](../backend/tests/test_multidomain_crag.py): CRAG pre-analyzer domain classification, polysemy collision detection, federated scatter-gather retrieval across domain partitions, calibrated RRF with 0.5x general discount, soft authority prior tie-breaking ($\alpha=0.08$), and epistemic synthesis with conflict matrix.

### Engineering PDF Extraction & Tag-Pinned CRAG Testing

To validate the 6-mode CAD geometry profiler (`engineering_cad`), coordinate-grid/matrix/logic/OCR extractors, industrial tag stemming, Docling-AST bypass chunking, `record_type` Qdrant indexing, and tag-pinned CRAG retrieval against compact fixtures generated by [`backend/scripts/generate_engineering_fixtures.py`](../backend/scripts/generate_engineering_fixtures.py):

```bash
cd backend
.\.venv\Scripts\python.exe -m pytest --noconftest tests/test_engineering_extractor.py tests/test_engineering_chunker_entities.py tests/test_engineering_crag_retrieval.py -v
```

- [`tests/test_engineering_extractor.py`](../backend/tests/test_engineering_extractor.py): Profiler routing, schedule row reconstruction, bidirectional rotated Cause & Effect matrices, logic sheets, CPU tiled RapidOCR, and `engineering_cad` cache/downgrade guards.
- [`tests/test_engineering_chunker_entities.py`](../backend/tests/test_engineering_chunker_entities.py): Industrial tag-stem expansion (`LOOP-*`, voting channels, `_R\d+` suffixes), Docling-AST bypass, legend-anchored parent assembly, and Qdrant `record_type` persistence.
- [`tests/test_engineering_crag_retrieval.py`](../backend/tests/test_engineering_crag_retrieval.py): Unfiltered semantic RRF, supplementary exact-tag pre-fetch, `fetch_document_legends()` (plus legacy `[]` fallback), FlashRank score-floor protection, and dynamic `top_n=12`.

### Windows Desktop, PDFium Stack & Licensing Testing

To validate desktop hardware probing, sidecar process-tree termination, setup gating, tray/window lifecycle, persisted SQLite LLM credentials, the `pypdfium2` fast-CPU stack, commercial licensing, and the CI copyleft gate:

```bash
cd backend
.\.venv\Scripts\python.exe -m pytest --noconftest tests/test_desktop_supervisor.py tests/test_desktop_hardware_and_bootstrap.py tests/test_desktop_app_lifecycle.py tests/test_llm_credentials_persistence.py tests/test_desktop_licensing.py tests/test_api_license_guard.py tests/test_installer_bytecode_staging.py tests/test_license_compliance_gate.py tests/unit/test_pdf_adapter.py tests/unit/test_pdf_fast_markdown.py -v
```

- [`tests/test_desktop_supervisor.py`](../backend/tests/test_desktop_supervisor.py): Win32 hardware probe (`probe_system_hardware`, GPU/OneDrive detection, compute recommendation), sidecar env, lifecycle and ordered shutdown, process-tree termination guard, pipe-close deadlock guard, Job Object teardown.
- [`tests/test_desktop_hardware_and_bootstrap.py`](../backend/tests/test_desktop_hardware_and_bootstrap.py): runtime C-extension verification (`pypdfium2`, `cryptography`, etc.), model readiness, compute switching, `/api/v1/system/{hardware,models}` desktop routes.
- [`tests/test_desktop_app_lifecycle.py`](../backend/tests/test_desktop_app_lifecycle.py): window/tray lifecycle, setup UI invariants (offline, blocker gating), icon resolution, quit ordering.
- [`tests/test_llm_credentials_persistence.py`](../backend/tests/test_llm_credentials_persistence.py): UI keys, `llm_compat_base_url`, and default provider surviving a simulated restart, `config/.env` fallback.
- [`tests/test_desktop_licensing.py`](../backend/tests/test_desktop_licensing.py), [`tests/test_api_license_guard.py`](../backend/tests/test_api_license_guard.py), & [`tests/test_installer_bytecode_staging.py`](../backend/tests/test_installer_bytecode_staging.py): Ed25519 DPAPI lease validation, clock-rollback guard, Read-Only Mode (`HTTP 402`), and sourceless `.pyc` staging contracts.
- [`tests/unit/test_pdf_adapter.py`](../backend/tests/unit/test_pdf_adapter.py), [`tests/unit/test_pdf_fast_markdown.py`](../backend/tests/unit/test_pdf_fast_markdown.py), & [`tests/test_license_compliance_gate.py`](../backend/tests/test_license_compliance_gate.py): closed-form `0|90|180|270` + `CropBox` transforms, nested Form XObject flattening, pure-CPU Markdown extraction (`pdfium_fast`), and automated AGPL/GPL dependency + AST import compliance checks.
- Frontend API/SSE unit tests: `cd frontend && node --test tests/api-error-and-sse.test.mts`
- Cloudflare Worker license server tests & typecheck: `cd license-server && npm.cmd test && npm.cmd run typecheck`

### Developer Gotchas & Debugging Lessons

Key operational gotchas distilled from development and testing:

- **Windows Host Python & Application Control Policy**: On Windows workstations where Application Control or AppLocker blocks dynamically compiled DLLs under non-system paths (e.g. pandas C-extensions triggering `ImportError: DLL load failed while importing indexing`), run targeted backend unit tests with `--noconftest` (e.g. `uv run pytest --noconftest <test_path>` or `.\.venv\Scripts\python.exe -m pytest --noconftest <test_path>` if `uv run pytest` hits a trampoline canonicalization error) or execute tests inside the Docker container.
- **`pypdfium2` Raw C-API Constraints (`pdf_adapter.py`)**: `pypdfium2>=5.0.0,<6.0` exposes `FPDFPageObj_GetMatrix` uniformly for both paths and Form XObjects (there is no `FPDFFormObj_GetMatrix`), requires a 4-tuple RGBA `fill_color=(255, 255, 255, 255)` on `page.render()`, and encodes line-break hyphens as Unicode `0x0002` (mapped back to `"-"` in `pdf_adapter.py` so paragraph unwrapping succeeds).
- **`rapidocr` v3 API & CPU Pinning**: `rapidocr` resolves transitively as v3 (`from rapidocr import RapidOCR`, not legacy `rapidocr_onnxruntime`). In [`engineering_extractor.py`](../backend/src/ingestion/engineering_extractor.py), `get_rapidocr_engine()` pins `EngineConfig.onnxruntime.use_cuda: False` (0 MB VRAM even in the GPU container) and honors `RAPIDOCR_MODEL_DIR`.
- **`record_type` Payload Index & Legacy Re-Sync**: `init_qdrant_collection()` registers the `record_type` `KEYWORD` payload index at startup, while pre-existing Qdrant points lack `record_type` until re-parsed/re-indexed via `POST /api/v1/documents/{doc_id}/retry?force_reparse=true` or `python -m src.ingestion.cli /app/data/raw --force` (`fetch_document_legends()` returns `[]` gracefully for legacy documents).
- **PowerShell Script Execution Policy (`npm.cmd`)**: When running npm scripts in Windows PowerShell where script execution is disabled (`npm.ps1 cannot be loaded`), invoke `npm.cmd` explicitly (e.g. `npm.cmd run build` or `npm.cmd run dev`).
- **Pydantic Model Subclassing in Docling-Core**: Tokenizers and processors inheriting from `docling_core.transforms.chunker.hierarchical_chunker.BaseTokenizer` inherit from Pydantic `BaseModel` without `extra="allow"`. Custom wrapper parameters (such as `max_tokens` or `model_name`) must be explicitly declared as type annotations on the subclass or filtered out before calling `super().__init__()`.
- **In-Flight Ingestion Cancellation Contract**: Document deletion routes must signal `IngestionOrchestrator.cancel_document(doc_id)` before purging storage. Any in-flight worker pipeline stage checks its cancellation token before proceeding to avoid ghost writes.
- **Local Qdrant In-Memory Payload Indexing**: Local in-process Qdrant (`:memory:`) ignores payload index creation (logging `UserWarning: Payload indexes have no effect in the local Qdrant`). Multi-domain filtering logic should be verified against a live server Qdrant container.
- **React 19 Hook Ordering & Error Boundary**: Never place React hook invocations after conditional returns or in changing order. Drawer panels (e.g. `SourcesDrawer`) must declare hooks unconditionally at top level. The application is wrapped in `<ErrorBoundary>` to isolate runtime render exceptions.
- **Test Database Isolation (`pytest --noconftest`)**: `backend/src/config.py:load_settings()` automatically detects active `pytest` runs and redirects default `DATA_DIR`/`DB_DIR` paths to an isolated process-scoped temporary directory when unset, preventing `--noconftest` test executions from writing synthetic rows to host `data/db/second_brain.db`.
- **WSL2/9P WAL Host Inspection Rule**: When Docker on Windows runs under WSL2, SQLite WAL shared memory does not coordinate reliably across the Windows/Linux 9P boundary. Host inspection tools (DB Browser, SQLite CLI, python scripts) must open `data/db/*.db` strictly in read-only mode (`?mode=ro`) while the container runs. Write operations or manual migrations should only run when the container is stopped.
- **Laya Classifier Payload Extraction**: `laya.Agent.predict()` yields predictions nested under an `answers` dictionary with the chosen label under key `choice` (not `answer`) and calibrated confidence under `answer_confidence`. Always use `_extract_laya_answer()` in [`classifier.py`](../backend/src/ingestion/classifier.py) to extract predictions defensively across schema versions, preventing spurious confidence zeroing and unwanted triggers of the opt-in LLM fallback.
- **HuggingFace Cache Resolution**: `SentenceTransformer` and `hf_hub_download` in `backend/src/ingestion/indexer.py` resolve models through `_resolve_hf_hub_cache()`, aligning cache lookups directly with `data/models/huggingface/hub` (matching `HF_HOME`) to prevent duplicate model weight downloads.
- **Split Persistence Lifecycle & Qdrant Re-Indexing**: SQLite (`data/db/`) resides directly on the host, while Qdrant vector storage is hosted in a Docker named volume (`second-brain_qdrant_storage`). Running `docker compose down -v` destroys Qdrant vector points without touching host SQLite rows. When vector points must be re-synced with SQLite, run batch re-indexing via `docker compose exec second-brain python -m src.ingestion.cli /app/data/raw --force` or embed existing chunk texts from `data/db/.backup/second_brain.db` without re-parsing raw PDFs.
- **CPU vs GPU Ingestion & Sparse Embedding Mode Drift**: In CPU mode (`docker compose up`), the embedder uses FastEmbed BM25 sparse vectors (`sparse_mode: bm25`). In GPU mode (`docker compose -f docker-compose.yml -f docker-compose.gpu.yml up`), BGE-M3 emits native learned sparse vectors (`sparse_mode: bge_m3`) in single-pass `torch.float16`. Embedding 5,211 chunks takes ~25s on CUDA vs ~6–8 mins on CPU (~15–20x speedup). If switching modes on an existing collection, re-index vectors to avoid degraded hybrid retrieval recall from mismatched sparse spaces.
- **Windows PowerShell Invocation Quirks**: In Windows PowerShell 5.1/7:
  1. `curl` is an alias for `Invoke-WebRequest`; call `curl.exe` explicitly when interacting with the REST API.
  2. The `@` sign in `-d @file.json` is PowerShell's splatting operator and must be quoted as `-d '@file.json'` to prevent `SplattingNotPermitted` parser errors.
  3. PowerShell 5.1 does not support `&&` as a command separator; chain statements using `;` or PowerShell conditional logic.
  4. Quotes inside JSON strings passed directly on the CLI must be escaped (e.g. `"{\`"message\`":\`"...\`"}"`) or saved to a `.json` file.
- **Chat SSE Streaming Route Contract**: The streaming conversational RAG route is mounted at `POST /api/v1/chat/completions` (accepting `ChatRequest`), streaming LangGraph reasoning steps, citations, and tokens over Server-Sent Events (SSE). Requesting `POST /api/v1/chat` returns `HTTP 405 Method Not Allowed`.
- **Windows Sidecar Shutdown**: Never call `pipe.close()` on a child's captured `stdout` while the reader thread is alive, and terminate the process tree (not just the parent PID); see invariant 29 in [system-architecture.md](system-architecture.md). A silent `except Exception: pass` around startup deserialization once hid a missing `import json` that wiped saved API keys; log parse failures instead.
