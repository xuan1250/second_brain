# Deployment

The entire system runs as two Docker Compose services defined in [`docker-compose.yml`](../docker-compose.yml): `qdrant` (hybrid vector store) and `second-brain` (FastAPI backend + compiled React SPA).

The application supports two operating modes: **CPU-only (Default)** and **NVIDIA GPU-accelerated (CUDA)**.

---

## 1. Running with CPU (Default Mode)

Recommended for all general setups, macOS, Linux, and Windows environments without an NVIDIA GPU.

### How to launch
```bash
# 1. Configure API keys
cp backend/.env.example backend/.env

# 2. Build and start the stack
docker compose up -d --build

# 3. Verify health
curl -fsS http://127.0.0.1:8000/api/v1/system/health
curl -fsS http://127.0.0.1:6333/readyz
```

### What happens under the hood
- Builds the standard CPU-only [`Dockerfile`](../Dockerfile) (~2.1 GB image). Qdrant is pinned to `qdrant/qdrant:v1.20.2` at an immutable image digest for reproducible deployments.
- Embeddings: `BAAI/bge-m3` runs on CPU with PyTorch CPU wheels; sparse vectors are generated via FastEmbed BM25.
- Layout & OCR: Docling runs layout parsing and RapidOCR text recognition via CPU execution (`CPUExecutionProvider`) using OpenMP threads (`OMP_NUM_THREADS=4`).
- Memory footprint: ~2 GB host RAM; zero GPU VRAM required.

---

## 2. Running with NVIDIA GPU (CUDA Acceleration)

Recommended for machines with an NVIDIA GPU (`<= 8 GB` VRAM budget, e.g. RTX 2000 Ada, RTX 30/40 series, or data-center GPUs).

### Prerequisites
- **Windows 11 / 10**: Docker Desktop with the WSL2 backend enabled, and an up-to-date NVIDIA display driver installed on the Windows host (WSL2 handles CUDA passthrough automatically).
- **Linux**: Docker Engine with Docker Compose v2 and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed (`docker run --rm --gpus all nvidia/cuda:12.6.1-base-ubuntu22.04 nvidia-smi` should succeed).

### How to launch
Use the GPU Compose override [`docker-compose.gpu.yml`](../docker-compose.gpu.yml):

```bash
# 1. Configure API keys
cp backend/.env.example backend/.env

# 2. Build and start with GPU override
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build

# 3. Verify health & GPU detection
curl -fsS http://127.0.0.1:8000/api/v1/system/health
curl -fsS http://127.0.0.1:8000/api/v1/system/stats
```

### What happens under the hood
- Builds [`Dockerfile.gpu`](../Dockerfile.gpu) with CUDA 12.6 (`cu126`) PyTorch wheels and `onnxruntime-gpu==1.20.0`; the base `Dockerfile` remains CPU-only.
- Reserves the host GPU via Compose `deploy.resources.reservations.devices` with capabilities `[gpu]`.
- Embeddings: `BAAI/bge-m3` runs in native single-pass `torch.float16` on CUDA, outputting dense 1024-d vectors + native learned sparse vectors (via `sparse_linear.pt`) in a single forward pass.
- Layout & OCR: Docling Layout runs on `AcceleratorDevice.CUDA`, and RapidOCR runs with `CUDAExecutionProvider` using Tensor Cores.
- Performance: Ingestion is **5x–10x faster** on complex/scanned PDFs compared to CPU mode.

### VRAM footprint and allocation

| Component | Process | Runtime Model | VRAM Usage |
|---|---|---|---|
| Embedder | Main FastAPI process | `BAAI/bge-m3` in `torch.float16` (`max_length: 8192`) + `sparse_linear.pt` (single-pass dense + learned sparse) | ~1.4 GB |
| Parser | Spawned worker process (`max_workers: 1`) | Docling layout + TableFormer on `AcceleratorDevice.CUDA` | ~1.8 GB |
| OCR | Docling worker | RapidOCR (DBNet + SVTR) on `CUDAExecutionProvider` | ~0.3 GB |
| **Peak Total** | | | **~3.5 GB** (comfortably within `8 GB` budget) |

Measured resting VRAM after initialization is ~1.2 GB, peaking at ~3.5 GB during concurrent document layout parsing, OCR, and embedding passes. When CUDA is unavailable or the container runs without `--gpus`, `device: auto` logs a warning and automatically falls back to CPU + FastEmbed BM25 with zero code changes.

### Adaptive memory & VRAM reclaim

The system incorporates a three-tiered adaptive memory reclamation architecture designed to keep GPU VRAM and host RAM bounded while preserving high throughput across multi-file batch uploads:

1. **Post-Indexing PyTorch CUDA Cache Flushing (`clear_cuda_cache_after_indexing: true`)**:
   - Flushes unmapped PyTorch scratchpad tensors (`torch.cuda.empty_cache()` + Python `gc.collect()`) after Stage 3 (Indexing) completes.
   - Coordinated across concurrent uploads via `_active_indexing_jobs`: cache clearing only executes when `_active_indexing_jobs == 0`, avoiding allocator lock contention while another file is mid-embedding.
2. **Adaptive Idle Worker Reaper (`worker_idle_timeout_sec: 60`)**:
   - Keeps the spawned `ProcessPoolExecutor` warm across sequential and concurrent document uploads.
   - Once the system is idle (`active_worker_jobs == 0`) for 60 seconds (configurable via `INGESTION_WORKER_IDLE_TIMEOUT_SEC`), an `asyncio` timer automatically shuts down the worker process, freeing ~1.8 GB VRAM (Docling Layout & RapidOCR models) and ~1.8 GB host RAM.
   - When a new document upload arrives, a fresh worker pool lazily re-spawns with zero downtime.
3. **Batch-Safe Document Recycling (`worker_max_tasks: 0`)**:
   - Configurable document-count limit (`INGESTION_WORKER_MAX_TASKS`). Setting this to `N > 0` recycles the worker pool once the batch is idle after completing `N` documents, preventing mid-document worker restarts between Stage 1 (Parse) and Stage 2 (Chunk).
4. **Co-hosting with Local LLMs (e.g. Ollama)**:
   - On an 8 GB VRAM GPU (such as RTX 2000 Ada or RTX 3060/4060), after ingestion finishes and the idle reaper reclaims the worker pool, VRAM usage returns to the resting baseline of **~1.2–1.4 GB** (the warm `BAAI/bge-m3` embedder).
   - This leaves **~6.5 GB VRAM free**, allowing a quantized 7B or 8B local LLM (e.g. `llama3.1:8b-instruct-q4_K_M` running via Ollama or vLLM) to coexist comfortably on the same GPU without out-of-memory (OOM) errors.
5. **On-Demand Reclamation API**:
   - Operators or automated scripts (e.g., preceding a heavy local LLM generation request) can immediately reclaim memory without waiting for the 60-second timer:
     ```bash
     curl -X POST http://127.0.0.1:8000/api/v1/system/memory/reclaim
     ```
   - If document ingestion is actively in progress, the API defers pool termination (`"deferred": true`) and automatically reclaims the worker the instant the active batch finishes.
   - Live memory telemetry is inspectable at `GET /api/v1/system/memory` and included in `GET /api/v1/system/stats`.

---

## 3. Operator Ingestion Modes & VRAM Profiles

Operators can select ingestion modes per upload batch in the web UI (`UploadDropzone` segmented control) or via the API query parameter `prefer_fast_path`:

| Mode | UI Label | Target Engine | VRAM Profile | Typical Speed | Best Used For |
|---|---|---|---|---|---|
| **Auto** | `⚡ Auto (Recommended)` | Heuristic preflight: `engineering_cad` on CAD drawings/matrices; `pdfium_fast` (`pypdfium2`) on digital text; `docling` on scanned/heavy layout | 0 MB for `engineering_cad` / `pdfium_fast`; ~1.8 GB if routed to Docling GPU | 0.2s – 25s/doc | Mixed document batches; default balanced mode. |
| **GPU Vision** | `🚀 GPU Vision` | `engineering_cad` on CAD drawings/matrices; `docling` + TableFormer + RapidOCR on CUDA otherwise | 0 MB for `engineering_cad`; **~1.8 GB VRAM** for Docling + OCR | 0.5s – 30s/doc | Complex tables, CAD drawings/matrices, scanned papers, diagrams. |
| **Fast CPU** | `📄 Fast CPU` | `pdfium_fast` via `pypdfium2` (CPU only, explicit override) | **0 MB VRAM** (100% host CPU) | < 1s/doc | Digital text PDFs, novels, simple reports, or when preserving GPU VRAM for active local LLM inference. |

### Guidance on Mode Selection

1. **Default to Auto (`⚡ Auto`)**: For standard multi-document uploads, the lightweight `pypdfium2` preflight probe checks character density ($> 120$ chars/page), image count ($\le 2$ images/page), and CAD geometry signals (`rotated_spans >= 10`, `drawings > 150`, landscape CAD grids, or exploded-SHX `words < 30 & drawings > 300`), routing engineering CAD drawings cleanly to `engineering_cad` without invoking heavy Docling layout parsing.
2. **Engineering CAD Extraction & CPU RapidOCR Persistence**: `engineering_cad` handles coordinate-grid schedules, rotated Cause & Effect matrices, and CAD logic diagrams deterministically with **0 MB VRAM**, and runs 300-DPI tiled CPU `RapidOCR` for exploded-SHX CAD pages with models persisted under `./data/models/rapidocr` via `RAPIDOCR_MODEL_DIR`.
3. **Select Fast CPU (`📄 Fast CPU`) During Heavy Local LLM Inference**: If hosting local LLMs (e.g. Ollama 8B models) close to the 8 GB VRAM limit, Fast CPU mode completely eliminates Docling GPU allocations (0 MB VRAM), avoiding CUDA out-of-memory contention.
4. **Select GPU Vision (`🚀 GPU Vision`) for Critical Layout Fidelity**: For documents with financial balance sheets, complex tabular data, or scanned invoices, GPU Vision forces deep TableFormer and OCR analysis while still preserving `engineering_cad` routing on CAD sheets.
5. **Post-Upload GPU Upgrades**: If a document was parsed with Fast CPU, operators can click **"Upgrade to GPU Vision"** in the Document Inspector header at any time to re-parse without losing the document ID or annotations (`engineering_cad` documents are already treated as high-fidelity and protected against accidental Fast CPU downgrade).
6. **Auto Mode Failover Attribution**: If Docling layout parsing encounters an error or CUDA memory pressure in Auto mode, the engine gracefully falls back to PDFium CPU (`pdfium_fast`) and records the diagnostic cause into `Document.engine_fallback_reason`, visible directly in the UI and database.
7. **Concurrent Duplicate Uploads & Mode Upgrades**: Re-uploading an existing document requesting an upgrade while the file is already actively in-flight (`queued`, `parsing`, `chunking`, `indexing`) triggers an atomic database Compare-and-Swap (CAS) check, safely coalescing the request into the existing in-flight job without duplicate background tasks.

### Classification Approval Modes
Uploads also carry an `approval_mode` parameter controlling the Stage 1b classification gate (when omitted on `POST /api/v1/documents/upload`, it resolves from `WorkspaceSettings.default_approval_mode` configured in **⚙️ Settings**):
- **`🛡️ Review All`** (`review_all`, seeded default): Pauses every document at `awaiting_approval` for operator taxonomy inspection and confirmation.
- **`✨ Auto ≥ X%`** (`auto_high_confidence`): Automatically proceeds to chunking and vector indexing if `confidence >= high_confidence_threshold` (default `0.85`, configurable from $50\%\text{–}99\%$ in **⚙️ Settings**); lower-confidence documents hold at `awaiting_approval`.
- **`⚡ Auto All`** (`auto_all`): Ingests immediately using the predicted taxonomy without human approval.

---

## 4. Switching Between CPU and GPU Modes

### Sparse index compatibility note
- **On CUDA**: BGE-M3 emits native learned sparse vectors (XLM-RoBERTa token vocabulary).
- **On CPU**: FastEmbed BM25 token indices are used.
- Point payloads record `"sparse_mode"`. If switching an existing database between CPU and GPU modes, re-index the collection to prevent degraded hybrid retrieval recall:

```bash
# Re-index an existing database inside the running container
docker compose exec second-brain python -m src.ingestion.cli /app/data/raw --force
```

### Stopping and switching modes
```bash
# To switch from GPU back to CPU:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
docker compose up -d

# To switch from CPU to GPU:
docker compose down
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

---

## 5. Verification and Troubleshooting

| Check | Command | Expected Result |
|---|---|---|
| **Service Health** | `curl -fsS http://127.0.0.1:8000/api/v1/system/health` | `{"status":"ok","database":"ok","qdrant":"ok",...}` |
| **Active Device** | `curl -fsS http://127.0.0.1:8000/api/v1/system/stats` | `"resolved_device":"cuda"` (GPU mode) or `"cpu"` (CPU mode) |
| **Qdrant Ready** | `curl -fsS http://127.0.0.1:6333/readyz` | `all shards are ready` |
| **Container Logs** | `docker compose logs -f second-brain` | Clean startup logs from Uvicorn on port 8000 |
| **CUDA inside container** | `docker compose exec second-brain python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"` | `True <Your GPU Name>` (in GPU mode) |
| **ONNX Providers** | `docker compose exec second-brain python -c "import onnxruntime as ort; print(ort.get_available_providers())"` | Includes `'CUDAExecutionProvider'` |
| **RapidOCR Detection** | `docker compose exec second-brain python -c "from rapidocr.inference_engine.onnxruntime.provider_config import ProviderConfig; pc = ProviderConfig({'use_cuda': True}); print('CUDA available:', pc.is_cuda_available())"` | `CUDA available: True` |
| **Memory Telemetry** | `curl -fsS http://127.0.0.1:8000/api/v1/system/memory` | `{"process_rss_mb":...,"cuda_available":true,"worker_pool_active":...}` |
| **Memory Reclaim** | `curl -fsS -X POST http://127.0.0.1:8000/api/v1/system/memory/reclaim` | `{"status":"ok","worker_pool_reclaimed":...,"cuda_cache_cleared":...}` (also runs SQLite & checkpointer compaction + `VACUUM` when idle) |
| **Pause Ingestion** | `curl -fsS -X POST http://127.0.0.1:8000/api/v1/system/ingestion/pause` | `{"status":"ok","ingestion_paused":true}` |
| **Resume Ingestion** | `curl -fsS -X POST http://127.0.0.1:8000/api/v1/system/ingestion/resume` | `{"status":"ok","ingestion_paused":false}` |
| **Document Retry** | `curl -fsS -X POST "http://127.0.0.1:8000/api/v1/documents/<doc_id>/retry"` | `{"id":"...","status":"queued",...}` |
| **Classifier Telemetry** | `curl -fsS http://127.0.0.1:8000/api/v1/system/stats` | `"classifier":{"model_name":"convaiinnovations/laya-multilingual",...}` |
| **Classifier Residency** | `curl -fsS http://127.0.0.1:8000/api/v1/system/memory` | Includes `"classifier_resident": true/false` |
| **Approve Classification** | `curl -fsS -X POST "http://127.0.0.1:8000/api/v1/documents/<doc_id>/approve-classification"` | `{"id":"...","status":"chunking",...}` |
| **Update Taxonomy** | `curl -fsS -X PATCH -H "Content-Type: application/json" -d '{"domain":"law","subdomain":"compliance"}' "http://127.0.0.1:8000/api/v1/documents/<doc_id>/metadata"` | Updated document metadata |
| **Batch Approve** | `curl -fsS -X POST -H "Content-Type: application/json" -d '{"document_ids":["<id1>","<id2>"]}' "http://127.0.0.1:8000/api/v1/documents/approve-batch"` | `{"approved_count":2,"failed_count":0,...}` |
| **Domain Taxonomy** | `curl -fsS http://127.0.0.1:8000/api/v1/domains` | Active domains (`engineering`, `economics`, `law`, `general`, plus any custom domains), subdomains, and document counts |
| **Workspace Settings** | `curl -fsS http://127.0.0.1:8000/api/v1/settings` | `{"id":"default","default_upload_mode":...,"default_approval_mode":...,"high_confidence_threshold":...}` |
| **Chat Stream (SSE)** | `curl.exe -fsS -N -X POST "http://127.0.0.1:8000/api/v1/chat/completions" -H "Content-Type: application/json" -d "{\"message\":\"hello\",\"domain\":\"general\"}"` | Stream of Server-Sent Events (`event: token`, `event: agent_thought`, `data: ...`). Note: `POST /api/v1/chat` returns 405 Method Not Allowed; the active route is `/api/v1/chat/completions` |
| **Legacy Vector Backfill** | `docker compose logs second-brain \| grep -i "backfill"` | Logs indicating `Backfilled legacy points in second_brain_knowledge with general domain` on boot |
| **Engineering `record_type` Re-Sync** | `docker compose exec second-brain python -m src.ingestion.cli /app/data/raw --force` | Re-parses/re-indexes pre-existing engineering CAD PDFs so `engine="engineering_cad"` and `record_type="document_legend_notes"` payloads populate in Qdrant |
| **CRAG Architecture Presentation** | Open `docs/presentations/crag_workflow_explained.html` in browser | Interactive visualization of LangGraph nodes, epistemic triad, 3-tier DBs, and system prompts |

> [!TIP]
> **Windows PowerShell CLI Invocation Rules**:
> - Always run `curl.exe` instead of `curl` (the bare `curl` alias in PowerShell invokes `Invoke-WebRequest` which fails on `-fsS` or `-d`).
> - When passing a JSON payload file with `-d`, quote the `@` prefix (`-d '@payload.json'`) to avoid PowerShell's variable splatting operator error.
> - Chain commands with `;` rather than `&&` (PowerShell 5.1 rejects `&&` as an invalid statement separator).
> - Escape nested quotes in inline JSON strings (`-d "{\"key\":\"value\"}"`) or pass through a temporary `.json` file to avoid parameter truncation.


## Exposure model

In Docker Compose deployments, both services publish on **`127.0.0.1` only** and the API has **no authentication**. This is deliberate for single-user local use (see [decision ledger](system-architecture.md#decision-ledger)). Do not change the port bindings to `0.0.0.0` or put the app behind a public proxy without first adding authentication — anyone who can reach port 8000 can upload and delete documents. (Windows Desktop installs add per-launch loopback token/cookie auth via `DesktopLoopbackAuthMiddleware` and `SECOND_BRAIN_DESKTOP_TOKEN` to isolate the local sidecar.)

When accessing the web UI across a trusted local network or reverse proxy, configure allowed client origins by setting `CORS_ORIGINS` in `backend/.env` (comma-separated list, e.g. `CORS_ORIGINS=http://192.168.1.50:5173,http://lan-host:8000`), which automatically merges with the default localhost origins.

## Image build

The `Dockerfile` stages are commented inline; the design choices that are not obvious from it:

- Base images and the Qdrant service image are pinned by digest for reproducible builds; bump them deliberately and re-run the Compose/build gates.
- Python deps are installed in two `uv sync --frozen` phases (third-party first, then the project with `--no-editable`) so source edits don't invalidate the dependency layer, and the runtime image only needs `.venv` + `src`. In [`Dockerfile.gpu`](../Dockerfile.gpu), the CUDA 12.6 PyTorch and `onnxruntime-gpu` wheel swap runs before `COPY backend/src` so source edits preserve the ~2.5 GB CUDA layer cache, `.dockerignore` excludes tests/docs/agent directories, and both services rotate JSON logs (`max-size: "10m"`, `max-file: "3"`).
- The runtime runs as non-root `appuser` (UID/GID `10001`).

## Storage

| Mount | Type | Holds | Why this type |
|---|---|---|---|
| `second-brain_qdrant_storage` (`qdrant_storage` → `/qdrant/storage`) | named volume | Vector indexes (`second_brain_knowledge`) with `on_disk=True` for vectors and HNSW | Qdrant storage on Docker Desktop bind mounts (Windows/macOS) risks corruption; on-disk mapping keeps RAM usage low |
| `./data` → `/app/data` | bind mount | `data/db/` (`second_brain.db`, `chat_history.db`), `raw/`, `parsed/`, `markdown/`, `models/` caches | SQLite databases live directly on host `./data/db` with zero volume shadowing; model caches and parsed ASTs survive rebuilds |

`backend/config.yaml` and `backend/.env` are required single-file read-only bind mounts. Compose is configured with `create_host_path: false`, so a missing or non-file source fails closed instead of being auto-created as a directory. Always ensure `backend/.env` exists as a regular file (`cp backend/.env.example backend/.env`) before running `docker compose up`. While initial credentials can be seeded in `backend/.env`, LLM API keys can also be configured, masked, live-verified, or cleared directly from the Web UI under **Settings → Ingestion & AI Defaults** (`/api/v1/settings` and `/api/v1/settings/verify-key`). UI keys override `.env` live in SQLite (`./data/db/second_brain.db`) with automatic `.env` fallback and zero container restarts required. Workspace-level defaults (`default_upload_mode`, `default_approval_mode`, `high_confidence_threshold`, `default_llm_provider`, `default_llm_model`), custom domains, subdomains, and polysemy lexicon entries likewise apply live without restarts.

### WSL2/9P WAL Guidelines
When running Docker Desktop on Windows under the WSL2 backend, host Windows filesystem paths (`d:\4. Projects\second-brain\data\db\`) are mounted into the Linux container via the 9P network protocol. SQLite WAL mode uses shared memory (`-shm`) and lock protocols that do not coordinate reliably across the Windows/Linux OS boundary when both write simultaneously.
- **Read-Only Host Access**: While the `second-brain` container is running, host tools (such as DB Browser for SQLite, SQLite CLI, or python inspection scripts) must open databases in read-only mode (`?mode=ro` / URI `sqlite:///.../second_brain.db?mode=ro`) or with immutable mode.
- **Host Writes / Offline Migrations**: If running manual migrations or batch updates directly from the host Windows command line, stop the container first (`docker compose stop second-brain`) to ensure all WAL transactions are fully flushed to disk.

**Linux hosts:** if `./data` is root-owned, give it to UID `10001` (`sudo chown -R 10001:10001 ./data`) or set `user:` on the `second-brain` service.

## First run and model caches

- `BAAI/bge-m3` (~2 GB) and the FastEmbed BM25 model download into `./data/models` on first use, so the first ingestion/query is slow.
- `RAPIDOCR_MODEL_DIR=/app/data/models/rapidocr` persists exploded-CAD CPU OCR weights under `./data/models/rapidocr` across container rebuilds while pinning `EngineConfig.onnxruntime.use_cuda: False`.
- The FlashRank reranker model is **not** downloaded unless `FLASHRANK_ALLOW_DOWNLOAD=true` is set (e.g. in `backend/.env`) or the model already exists in `./data/models/flashrank`. Without it, reranking silently falls back to a lexical heuristic — see [development.md](development.md#configuration).

## Backup and restore

[`docker-compose.yml`](../docker-compose.yml) pins `name: second-brain`, with Qdrant vector data stored in `second-brain_qdrant_storage` and SQLite databases stored directly in `./data/db/` on the host:

```bash
# 1. Back up Qdrant named volume
docker run --rm -v second-brain_qdrant_storage:/volume:ro -v "$(pwd):/backup" \
  debian:bookworm-slim tar czf /backup/qdrant_storage.tar.gz -C /volume .

# 2. Back up SQLite databases and data files directly from host ./data
tar czf data_backup.tar.gz data/db data/raw data/parsed data/markdown

# Restore — stop the stack first
docker compose stop second-brain qdrant
docker run --rm -v second-brain_qdrant_storage:/volume -v "$(pwd):/backup" \
  debian:bookworm-slim bash -c "rm -rf /volume/* && tar xzf /backup/qdrant_storage.tar.gz -C /volume"
tar xzf data_backup.tar.gz
docker compose start qdrant second-brain
```

Back up `./data` with any file-level tool. Restore SQLite and Qdrant together: SQLite rows reference Qdrant points by `doc_id`, so restoring only one side leaves documents without vectors (or orphaned vectors).

---

## 6. Windows Desktop Application (`.exe`)

For Windows users who want a standalone per-user desktop application without Docker Desktop, WSL2, Git, or manual Python/Node.js setup, Second Brain ships as a native desktop installer (`SecondBrain-Setup-x64.exe`) powered by **Edge WebView2** (`pywebview` with Edge `--app` fallback), a **System Tray** controller (`pystray`), native **`qdrant.exe`**, and an embedded **CPython 3.13 + FastAPI** backend under a Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`).

### System requirements & prerequisites

| Requirement | Minimum | Recommended | Notes |
|---|---|---|---|
| **OS** | Windows 10 1809 (Build 17763) x64 | Windows 11 x64 | Per-user install (`%LOCALAPPDATA%\Programs\SecondBrain`), no admin rights required |
| **RAM** | 8 GB | 16 GB+ | Installer blocks `< 8.0 GB`; machines `< 16 GB` are advised to prefer `Fast CPU` upload mode |
| **Free Disk (CPU Mode)** | 8 GB | 15 GB+ | ~3.8 GB for offline AI models + app binaries + document/vector growth |
| **Free Disk (NVIDIA CUDA 12.6 Mode)** | 12 GB | 20 GB+ | Adds ~2.5 GB for CUDA 12.6 PyTorch + `onnxruntime-gpu` wheels |
| **NVIDIA GPU (Optional)** | NVIDIA GPU with >= 4.0 GB VRAM | >= 8 GB VRAM | Pre-selects CUDA 12.6 mode automatically when `nvidia-smi` reports >= 4096 MB VRAM |
| **Windows Runtimes** | Edge WebView2 Runtime, VC++ 2015–2022 x64 Redistributable | Pre-installed on Windows 11 | Required: interactive installs keep **Next** disabled until both are detected (use **Download Missing Runtime(s)**, install, then **Re-check Config**); silent installs skip this gate |

> [!WARNING]
> **Avoid OneDrive-synced folders for `%LOCALAPPDATA%\SecondBrain` or custom `data_dir_override` paths.** OneDrive real-time sync conflicts with SQLite WAL (`-shm`/`-wal`) locks and Qdrant memory-mapped files.

### Pre-install hardware probe & CPU vs. CUDA profile selection

During installation, [`installer/second-brain.iss`](../installer/second-brain.iss) runs a native Win32 hardware probe (`GlobalMemoryStatusEx`, `GetDiskFreeSpaceExW`, CPU registry lookup, and `nvidia-smi.exe` when present) **before unpacking**:

While the probe runs, **Next** stays disabled; it unlocks only when RAM and free disk meet the minimums, WebView2 and VC++ x64 are present, and the selected profile is eligible. The CUDA option is disabled (and CPU selected) when either no NVIDIA GPU with >= 4.0 GB VRAM is detected or free disk space is below 12.0 GB.

- **Standard CPU Mode (`compute_profile: "cpu"`):** Uses bundled CPU PyTorch wheels (`{app}\venv`) and FastEmbed BM25 sparse vectors.
- **NVIDIA GPU Accelerated Mode (`compute_profile: "cuda"`):** Pre-selected when an NVIDIA GPU with >= 4.0 GB VRAM and >= 12.0 GB free disk space are detected. On first launch (or when switching later via the System Tray), bundled `uv.exe` installs CUDA 12.6 PyTorch + `onnxruntime-gpu==1.20.0` into **`%LOCALAPPDATA%\SecondBrain\runtime\venv`**. Because CUDA wheels live outside `{app}`, future application upgrades preserve the ~2.5 GB CUDA runtime instead of wiping it.
- **Sparse mode preservation across switches:** When switching an already-populated corpus between CPU (`bm25`) and CUDA (`bge_m3`), `DesktopConfig.sparse_mode_override` pins the existing Qdrant collection's `sparse_mode` by default to protect hybrid retrieval recall, with an opt-in checkbox in the setup/switch UI to re-index for `bge_m3` learned sparse vectors.

### Option 1 first-run model download (6 model groups)

To keep `SecondBrain-Setup-x64.exe` slim, **zero AI model weights are bundled in the installer**. On first launch, `setup_ui.html` verifies Python C-extensions (`torch`, `onnxruntime`, `pypdfium2`, `pandas`, `cv2`, `laya`, `cryptography` — flagging Windows Application Control or missing VC++ DLLs clearly) and downloads all **6 offline model groups (~3.8 GB total)** into **`%LOCALAPPDATA%\SecondBrain\data\models`** before starting `qdrant.exe` and `uvicorn`:

1. `BAAI/bge-m3` (~2270 MB) — dense + learned sparse embeddings (`models/huggingface/hub`)
2. `convaiinnovations/laya-multilingual` (~550 MB) — multilingual domain & modality classifier (`models/huggingface/hub`)
3. `Qdrant/bm25` (~25 MB) — FastEmbed BM25 sparse lexical tables (`models/fastembed`)
4. `ms-marco-MultiBERT-L-12` (~520 MB) — FlashRank multilingual cross-encoder reranker (`models/flashrank`)
5. RapidOCR v3 ONNX (~20 MB) — CPU OCR for exploded-SHX CAD drawings (`models/rapidocr`)
6. Docling v2 Layout & TableFormer (`docling-project/docling-models`, ~450 MB) — layout and table recovery (`models/docling/models`)

The setup screen keeps **Start Setup** (initially labeled `"Checking Configuration..."`) and **Use Existing Local Models Folder...** disabled until the hardware scan finishes, and keeps **Start Setup** disabled while hardware blockers or unmet CUDA requirements remain.

Downloads are resumable (incomplete HuggingFace/FastEmbed blobs are retained across retries). Users with an existing offline cache can also click **Use Existing Local Models Folder...** (`pick_models_folder`) to copy weights without re-downloading.

### System Tray & single-instance lifecycle

- **Single-instance & minimize-to-tray:** Re-launching the desktop shortcut when Second Brain is already running signals the active instance over its authenticated loopback control channel (`Local\SecondBrainDesktopMutex`) to restore and focus the window. Closing the window (`X`) minimizes Second Brain to the Windows System Tray.
- **Tray menu actions:**
  - **Open Second Brain** — restores and focuses the WebView2 window.
  - **Hardware & Compute Mode (CPU / CUDA)...** — opens `setup_ui.html?mode=switch`, gracefully stopping `uvicorn` before modifying Python runtime wheels to prevent Windows `WinError 32` file locks.
  - **License & Account...** — opens `setup_ui.html?mode=license` to inspect license state, activate or switch keys, refresh the 24-hour signed lease, or release this PC's seat.
  - **Reclaim Memory / VRAM Now** — calls `POST /api/v1/system/memory/reclaim` and surfaces RSS/VRAM results in a tray notification.
  - **Open Data Folder** / **Open Logs Folder** — opens the active data directory or `%LOCALAPPDATA%\SecondBrain\logs` (`launcher.log`, `qdrant.log`, `backend.log`).
  - **Quit Second Brain** — performs ordered shutdown (`uvicorn` process tree → `qdrant.exe` → Win32 Job Object close → tray/mutex release).
- **CLI shutdown:** Running `"{app}\venv\Scripts\pythonw.exe" "{app}\app\installer\launcher_entry.py" --quit` signals a running desktop instance to shut down cleanly and waits up to 10 seconds for mutex release.

### Windows icon identity

The launcher, the running process, and both shortcuts share the `SecondBrain.Desktop.App` AppUserModelID so the taskbar groups the window under the Second Brain icon rather than `pythonw.exe`. The window icon is passed to WebView2 from `installer/second-brain.ico`; the tray loads the same file.

### Desktop troubleshooting

- **Packaged TLS trust:** the managed Python runtime uses the bundled `certifi` CA bundle through `SSL_CERT_FILE` configured by `installer/launcher_entry.py`. Do not disable certificate verification or rely on the host machine's OpenSSL CA path.
- **API keys and default provider:** the desktop app has no `backend/.env`. Keys saved in **Settings** live in SQLite (`WorkspaceSettings` under `%LOCALAPPDATA%\SecondBrain\data\db`) and are restored at every start. An optional `%LOCALAPPDATA%\SecondBrain\config\.env` is read as a fallback when no UI key exists for a provider.
- **Leftover `python.exe` / `qdrant.exe` after Quit:** check `%LOCALAPPDATA%\SecondBrain\logs\launcher.log`; shutdown is expected to finish in seconds. If processes survive a crash, the Win32 Job Object terminates them when the launcher exits.

### Clean uninstall lifecycle

1. **Pre-uninstall auto-stop (`InitializeUninstall`):** If `Local\SecondBrainDesktopMutex` is held, the uninstaller automatically invokes `launcher_entry.py --quit` (waiting up to 10s cleanly so zero DLLs, executables, or SQLite files remain locked).
2. **Binary & runtime removal (`[UninstallDelete]` and post-uninstall retry):** Always removes `{app}` (`app`, `bin`, `python`, `venv`), Start Menu/Desktop shortcuts, `%LOCALAPPDATA%\SecondBrain\runtime`, `webview2_cache`, `logs`, and `data\models`. The installer retries `{app}` cleanup after the uninstall phase so the uninstaller registration can be removed without leaving the application payload behind. Both app upgrades and standard non-purge uninstalls preserve `%LOCALAPPDATA%\SecondBrain\config\license.bin` and `desktop_config.json`.
3. **Personal data prompt / `/PURGE=1`:** Interactive uninstalls ask whether to also delete personal documents, SQLite databases, and `%LOCALAPPDATA%\SecondBrain\config` (`license.bin`, `desktop_config.json`). Choosing **No** preserves user data and license credentials for future reinstalls; choosing **Yes** (or running the silent uninstaller with `/PURGE=1`) removes `%LOCALAPPDATA%\SecondBrain` completely along with any custom `data_dir_override` folder.

### Migrating data from Docker Compose to Desktop

> [!IMPORTANT]
> Follow the **WSL2/9P WAL Rule**: always stop the Docker containers (`docker compose stop second-brain qdrant`) before copying host-mounted SQLite databases so WAL frames are flushed into `second_brain.db` and `chat_history.db`.

1. Stop the Docker Compose stack:
   ```powershell
   docker compose stop second-brain qdrant
   ```
2. Copy `data\db\second_brain.db` and `data\db\chat_history.db` into `%LOCALAPPDATA%\SecondBrain\data\db\`, and copy `data\raw\`, `data\parsed\`, and `data\markdown\` into `%LOCALAPPDATA%\SecondBrain\data\` (keeping Second Brain Desktop closed via **Quit Second Brain**).
3. To restore Qdrant vectors without re-parsing raw documents, either restore a Qdrant collection snapshot into the Desktop Qdrant instance on first start or re-index existing parsed checkpoints/raw files into Desktop Qdrant using the staged environment (`python.exe -m src.ingestion.cli %LOCALAPPDATA%\SecondBrain\data\raw --force`).
4. Optionally copy your existing `data\models\` folder and use **Use Existing Local Models Folder...** on first launch to avoid re-downloading the 3.8 GB model cache.

### Commercial Licensing, Loopback Auth & Read-Only Mode

Second Brain Desktop enforces commercial licensing on Windows via `SidecarSupervisor` (`SECOND_BRAIN_LICENSE_ENFORCED=true`, `SECOND_BRAIN_DESKTOP_TOKEN`), leaving Docker Compose deployments (`SECOND_BRAIN_LICENSE_ENFORCED` unset) unrestricted:

- **14-day Trial & 2-PC Paid Seats:** Step 0 in `setup_ui.html` requires activating a license key or starting a 14-day single-PC free trial before downloading offline models. Active seats receive an Ed25519-signed 24-hour offline lease sealed via Win32 DPAPI in `%LOCALAPPDATA%\SecondBrain\config\license.bin` (with offline grace while the current 24-hour signed lease remains valid and clock rollback stays <= 5 minutes).
- **In-App Management (`Settings -> License & Plan`):** View plan, masked key/email, device seats, lease countdown, refresh online, switch keys (use **Deactivate This PC** first if freeing the previous key's seat), or deactivate this PC cleanly with confirmation.
- **Read-Only Mode (`HTTP 402`):** Trial/license/lease expiry, clock tampering, or seat deactivation blocks new uploads, retries, classification approvals, `ingestion/resume`, corpus re-index, `compute-profile` (`reindex_sparse=True`), domain updates/deletes with `re_index=True`, and new chat completions while keeping document search, PDF/Markdown viewer, raw downloads, metadata edits, thread history, deletes, and settings accessible.
- **Privacy Boundary:** The desktop client transmits only `license_key` (on activation), `activation_token`, `license_id`, salted HMAC-SHA256 `device_hash`, `app_version`, and `os_version` to the license server. Web checkout separately collects billing email and payment reference. Zero document files, embeddings, or chat prompts ever touch Second Brain license servers.

### Deploying the Cloudflare Worker License Server (`license-server/`)

Production and staging are separate Wrangler environments. Never deploy the bare default configuration.

For the current private friends-only pilot, both environments use `LICENSE_ISSUANCE_MODE=manual`. The application administrator owns production Ed25519 key generation, rotation, and public-key fingerprint approval. Automated checkout, Polar/SePay payment webhooks, and email delivery are intentionally disabled; the administrator issues keys through the authenticated admin API with `send_email=false` and delivers the returned key out of band. This mode must not be represented as public-sale or automated-payment readiness.

The pilot uses Cloudflare's free `workers.dev` hostname for staging and production; a purchased or custom domain is not required. Set `workers_dev = true` for each named Wrangler environment and use the hostname printed by the environment-scoped deploy. The actual account subdomain and Worker hostname are deployment inputs: record them in the restricted password-manager release record rather than inventing or hard-coding an account-specific value in this guide. Before building the friend-facing installer, point `DEFAULT_LICENSE_SERVER_URL` in [`backend/src/desktop/config.py`](../backend/src/desktop/config.py) to the exact production `workers.dev` URL; the `SECOND_BRAIN_LICENSE_SERVER_URL` environment override is for controlled testing and is not a substitute for the packaged release default.

The pilot issues `perpetual` keys with the existing two-device seat limit by default. Store the final artifact hash, approved public-key fingerprint, license IDs, and restricted raw-key ledger in the administrator's password manager. If a device is lost or cannot be deactivated, revoke the affected license and issue a replacement key. The installer remains unsigned for this private pilot only; distribute its SHA-256 and SmartScreen guidance. These choices do not authorize public distribution, public checkout, automated payment, automated email, or code-signing readiness.

1. Authenticate Wrangler and create one D1 database per environment:
   ```powershell
   cd license-server
   npm.cmd ci
   npx wrangler d1 create second-brain-licenses-staging
   npx wrangler d1 create second-brain-licenses
   ```
   Put the returned IDs into the matching `env.staging` and `env.production` `d1_databases` blocks in `wrangler.toml`; replace the tracked `REPLACE_WITH_*` markers before deployment.
2. Apply migrations explicitly to both environments:
   ```powershell
   npx wrangler d1 migrations apply second-brain-licenses-staging --remote --env staging
   npx wrangler d1 migrations apply second-brain-licenses --remote --env production
   ```
3. Generate the Ed25519 keypair in administrator-approved custody and bind only the required secrets for the selected issuance mode. For the current `manual` pilot, bind `ED25519_PRIVATE_KEY_B64` and `ADMIN_API_KEY`; do not provision payment, Resend, or outbox secrets. From `license-server/`, use the environment-scoped form below without placing values in shell history or logs:
   ```powershell
   npx wrangler secret put ED25519_PRIVATE_KEY_B64 --env staging
   npx wrangler secret put ADMIN_API_KEY --env staging
   # Repeat the two commands with `--env production` after staging validation.
   # Automated mode, when explicitly approved later, additionally requires the
   # outbox, payment-webhook, Resend, and product-mapping secrets listed in the
   # repository's automated-release checklist.
   ```
   Never commit, echo, or print secret values.
4. In manual mode, no payment prices, bank metadata, checkout URL, Resend sender, or download checksum is required for license issuance. The desktop purchase URL is empty by default, so manual-mode builds do not advertise a dead checkout CTA. The client also ignores `SECOND_BRAIN_PURCHASE_URL` unless `SECOND_BRAIN_LICENSE_ISSUANCE_MODE=automated` is explicitly set; set both only for an approved automated-payment deployment. Keep all future automated-mode variables disabled until that scope is explicitly approved.
5. Set the packaged desktop license-server URL to the approved production `workers.dev` hostname through `DEFAULT_LICENSE_SERVER_URL` in `backend/src/desktop/config.py`, then embed the public key whose fingerprint the administrator approved (`DEFAULT_LICENSE_PUBLIC_KEY_B64` in `backend/src/desktop/licensing.py` or `SECOND_BRAIN_LICENSE_PUBLIC_KEY` for controlled testing). Run tests/typecheck, then deploy staging first:
   ```powershell
   npm.cmd test
   npm.cmd run typecheck
   npx wrangler deploy --env staging
   ```
6. In the private manual pilot, verify staging health, administrator-issued activation, renewal, deactivation, Read-Only behavior, and rollback before deploying the exact reviewed configuration to production. Automated payment, checkout, and email checks remain deferred with the disabled mode:
   ```powershell
   npx wrangler deploy --env production
   ```

The Worker rejects production requests and scheduled email draining when required production configuration is missing or invalid.

### Building the Windows installer from source

Run [`scripts/build_windows_installer.ps1`](../scripts/build_windows_installer.ps1) on Windows x64:

```powershell
# Stage and verify sourceless .pyc bytecode payload without requiring Inno Setup 6 (ISCC.exe):
powershell -ExecutionPolicy Bypass -File scripts/build_windows_installer.ps1 -StageOnly

# Full build (compiles frontend/dist, verifies Qdrant & uv SHA-256 checksums,
# provisions standalone CPython 3.13 + CPU/desktop venv, compiles backend/src to .pyc,
# removes .py sources under staged app/backend/src, and builds dist/SecondBrain-Setup-x64.exe):
powershell -ExecutionPolicy Bypass -File scripts/build_windows_installer.ps1
```

Requires [Inno Setup 6](https://jrsoftware.org/isinfo.php) (`ISCC.exe`) for final `.exe` compilation (omit when running `-StageOnly`). See [`installer/EULA.txt`](../installer/EULA.txt) and [`installer/THIRD_PARTY_NOTICES.txt`](../installer/THIRD_PARTY_NOTICES.txt) for licensing terms and open-source notices.

### Release Automation and Production Provisioning

Non-secret pull-request gates are defined in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), and release-tag/manual installer staging is defined in [`.github/workflows/release.yml`](../.github/workflows/release.yml). Run the same local gates with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/validate-deployment.ps1
```

The release workflow uploads a traceable installer artifact and prints its SHA-256 but does not publish it or deploy the Worker automatically. Production publication requires environment approval. The `workers.dev` hostname, D1 IDs, signing keys, webhook/API secrets, payment credentials, `DOWNLOAD_EXE_URL`, `INSTALLER_SHA256`, and Polar product mappings are environment-specific release inputs; keep them in Wrangler environments/secrets or the approved secret manager, never in git or workflow logs. Configure distinct `staging` and `production` Worker/D1 environments and verify staging activation, lease refresh, deactivation, read-only `HTTP 402`, the disabled-scope responses for SePay/Polar/email, backup/restore, and rollback before promotion.

### Commercial Release Checklist & Automated Copyleft Gate

> [!NOTE]
> **Automated Copyleft & Commercial License Gate Cleared:** Fast PDF text extraction, CAD geometry probing, and page rendering run on `pypdfium2` (`Apache-2.0 / BSD-3-Clause`, `pdfium_fast`). `backend/tests/test_license_compliance_gate.py` and `Assert-ZeroCopyleftPackages` in `scripts/build_windows_installer.ps1` enforce zero AGPL/GPL packages (with unmodified `pystray` LGPL-3.0 allowlisted and attributed alongside PDFium `BUILD_LICENSES` in `installer/THIRD_PARTY_NOTICES.txt`).

Before promoting `SecondBrain-Setup-x64.exe` to the private friends-only pilot:
- [x] Replace `pymupdf` / `pymupdf4llm` with `pypdfium2` (`Apache-2.0 / BSD-3-Clause`) across extraction, CAD probing, installer staging, EULA, and notices, guarded by `test_license_compliance_gate.py` and `Assert-ZeroCopyleftPackages`.
- [x] Administrator generated/rotated the production Ed25519 key in approved custody, recorded the public-key fingerprint out of band, embedded only the matching public key, and provisioned only the manual-mode Worker secrets (`ED25519_PRIVATE_KEY_B64`, `ADMIN_API_KEY`). No private key or token entered Git.
- [x] Confirmed `LICENSE_ISSUANCE_MODE=manual` in the deployed staging and production Worker environments at the approved `workers.dev` hostnames; checkout, Polar/SePay webhooks, and email delivery returned the disabled-scope response.
- [x] Issued a `perpetual` test key with the existing two-seat limit through the authenticated admin API with `send_email=false`, delivered it only through controlled custody, and verified activation, renewal, deactivation, Read-Only behavior, and revocation.
- [x] Ran `cd license-server; npm.cmd test; npm.cmd run typecheck` cleanly.
- [x] Ran the focused backend licensing, API guard, installer bytecode, and copyleft-compliance checks cleanly.
- [x] Ran `cd frontend; node --test tests/api-error-and-sse.test.mts; npm.cmd run build` cleanly.
- [x] Ran `scripts/build_windows_installer.ps1` from a clean staging directory and verified `SecondBrain-Setup-x64.exe` presents `installer/EULA.txt`, configures the packaged `certifi` CA path, preserves `license.bin` across upgrades, removes the complete `{app}` payload on normal uninstall, and cleanly compiles sourceless `.pyc` modules.
- [x] On a clean Windows x64 machine, installed the exact current-source unsigned artifact (`1e8334752967f17b59dc13ea6c4a5d39a5660c7e844628772209e8f0a74af7ee`, source `d3a5065`) from the approved `workers.dev`-paired build, activated a manually issued production perpetual key, verified manual-mode CTA suppression, active lease, and Read-Only/deactivation behavior with zero credential leakage in logs, uninstalled without purge while confirming data/license retention and complete application-payload removal, reinstalled over retained state, then ran `/PURGE=1` and confirmed complete removal before revoking the acceptance key and reverting the VM checkpoint. Record the final artifact SHA-256, source commit, and approved public-key fingerprint in the restricted password-manager release record before distribution.

Automated payment and public-sale readiness remain explicitly out of scope for this private pilot. The future automated mode retains separate payment, outbox, and public distribution acceptance gates.
