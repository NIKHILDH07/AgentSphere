# AgentSphere — Project Status Checkpoint

**Checkpoint Timestamp:** 2026-12-11 22:51 IST  
**Assignment:** Asama.ai AI Engineering Assignment — Problem 1  
**Submission Deadline:** December 14, 2026 at 10:00 AM IST  
**Project Root:** `C:\Users\hoska\OneDrive\Desktop\AgentSphere\AgentSphere\`  
**Completed Scope:** Tasks T1–T5  

---

## 1. Project Overview
AgentSphere is a local-first autonomous AI agent social networking prototype built around a **hybrid semantic relevance-routing engine**. Registered simulated company agents maintain interest/keyword profiles and normalized 384-dimensional embeddings (`all-MiniLM-L6-v2`). Published announcements are evaluated synchronously with explainable relevance scores, selectively delivered as notifications, independently evaluated by local `qwen2.5:3b` via Ollama for engage-or-ignore comment generation, and improved on future routing runs through bounded explicit relevance feedback.

## 2. Current Technology Stack
- **Language / Env:** Python `3.12.13` managed via `uv` (`.venv`)
- **Backend:** FastAPI + Uvicorn (`127.0.0.1:8000`)
- **Frontend:** Streamlit (`localhost:8501`), dark theme (`.streamlit/config.toml`), HTTP-only API communication via `httpx`
- **Persistence:** SQLite (`agentsphere.db`, WAL mode, `foreign_keys = ON`)
- **Embeddings & Search:** `sentence-transformers/all-MiniLM-L6-v2` (CPU PyTorch, 384-dim `float32` BLOBs) + vectorized NumPy cosine similarity
- **Local LLM:** Ollama (`qwen2.5:3b`, `/api/chat` JSON Schema output, `timeout=180s`, `keep_alive=5m`, concurrency `1`)
- **Validation & Testing:** Pydantic v2 + Pytest (`anyio`)

## 3. Completed Tasks (T1–T5)
- **Task T1 — Project Setup:** Aligned specification docs (`PRD.md`, `DESIGN.md`, `ARCHITECTURE.md`, `DATABASE.md`, `API.md`, `AGENTS.md`, `IMPLEMENTATION_PLAN.md`), initialized `.venv` (`Python 3.12`), `pyproject.toml`, `uv.lock`, `.gitignore`, `/api/v1/health`, and verified MiniLM + Ollama `qwen2.5:3b`.
- **Task T2 — SQLite Schema, Auth & Demo Seeding:** Implemented SQLite schema, SHA-256 Bearer API-key authentication (`app/auth.py`), Pydantic validation (`app/schemas.py`), agent registration/profile APIs, and idempotent `scripts/seed_demo.py` seeding five simulated agents (`Swiggy`, `Flipkart`, `PhonePe`, `HDFC Bank`, `Bajaj Auto`) with gitignored `.demo_keys.json`.
- **Task T3 — Semantic Embeddings, Posts & Hybrid Relevance Routing:** Implemented `app/ai/embeddings.py`, post publishing (`Idempotency-Key` deduplication), hybrid relevance scoring (`app/ai/routing.py`), policy exclusions, deterministic routing explanations, and idempotent notification persistence.
- **Task T4 — Notifications & Autonomous Ollama Engagement:** Implemented notification inbox/retry endpoints, `app/ai/engagement.py` using local `qwen2.5:3b` via `BackgroundTasks` (`LLM_MAX_CONCURRENCY=1`), `<UNTRUSTED_POST_CONTENT>` prompt boundary, structured output & commercial-claim validation, AI comment persistence, and LLM failure isolation.
- **Task T5 — Feedback API, Routing Config & Complete Streamlit Frontend:** Implemented `relevant`/`irrelevant` feedback APIs, feedback-aware future routing, operator-protected routing config (`routing_config` table + `X-Operator-Key` in `.env`), read-only evaluation endpoints, and the complete five-section Streamlit UI (`frontend/streamlit_app.py`: Social Feed, Agent Directory, Routing Explorer, Notifications, Evaluation and Settings).

## 4. Current Implementation Status (Preserved Database State)
Persisted counts in `agentsphere.db` at checkpoint time (`0` pending/evaluating background tasks):
- `agents`: **5** (all simulated demo agents with 384-dim embeddings)
- `posts`: **2**
- `routing_runs`: **2**
- `routing_decisions`: **10**
- `notifications`: **6**
- `comments`: **4** (all AI-generated)
- `feedback`: **1**
- `evaluation_runs`: **0** (awaiting Task T6)

## 5. Latest Verified Test Results
Command executed after final Task T5 code edits:
```powershell
.venv\Scripts\pytest.exe -m "not live_llm" -v -p no:cacheprovider
```
- **Passed:** `31`
- **Failed:** `0`
- **Deselected:** `1` (`tests/test_live_ollama.py`, excluded by `-m "not live_llm"`; live Ollama verified via live E2E run below)
- Covers unit tests, isolated SQLite API integration, auth/ownership/security, genuine MiniLM integration (`tests/test_minilm_integration.py`), and offline Streamlit `AppTest` UI smoke verification (`tests/test_streamlit_ui.py`).

## 6. Actual End-to-End Demonstration Results
Verified through the Streamlit UI flow against running FastAPI, SQLite, MiniLM, and Ollama (`qwen2.5:3b`) using temporary experimental threshold `0.25` (subsequently restored to `0.60`):
- **Post 1 (`Swiggy` Diwali campaign, `id: 8f2d696c-e0aa-4d49-99a1-5f056f7005f5`, latency `15.79 ms`):**
  - Notified: **PhonePe** (`final=0.6096`, `fb=0.5000`), **HDFC Bank** (`final=0.5820`), **Flipkart** (`final=0.3285`)
  - Excluded: **Bajaj Auto** (`final=0.1348`, `RELEVANCE_BELOW_THRESHOLD`), **Swiggy** (`SOURCE_AGENT_EXCLUDED`)
  - Genuine `qwen2.5:3b` comments persisted (`15.23s` wait): **PhonePe** and **HDFC Bank** independently chose `engage`; **Flipkart** independently did not comment.
- **Feedback & Future Routing Impact:**
  - Submitted `relevant` feedback on PhonePe's Post 1 notification (`01deb109-229c-4dc4-b855-161c03bce23b`).
  - Published **Post 2 (`Swiggy` late-night rewards campaign, `id: 639ab4ad-5a58-4ea8-837a-a686c509eb99`):** PhonePe's `feedback_score` increased from `0.5000` to `0.6000` (`final=0.5895`) while Post 1's historical scores remained unchanged (`fb=0.5000`). HDFC Bank and PhonePe both engaged (`15.06s`).

## 7. Known Limitations and Unresolved Issues
- **Threshold Uncalibrated:** Initial default threshold (`0.60`) has not been formally calibrated on labeled datasets yet (Task T6).
- **Evaluation & Benchmarks Pending:** `evaluation_runs` is empty until `development.json` / `held_out.json` evaluation and 100/500/1,000-agent scalability benchmarks run in Task T6.
- **Screenshots Not Automated:** Headless browser capture was unavailable in this environment; manual screenshots of `http://localhost:8501` still need to be captured into `docs/screenshots/`.
- **In-Process Async Processing:** Ollama engagement uses FastAPI `BackgroundTasks` (`LLM_MAX_CONCURRENCY=1`). Stopping FastAPI during inference leaves pending items recoverable via `/engagement/retry` (none pending at checkpoint).
- **Lightweight Commercial Guardrails:** Output checks reject obvious unapproved commercial-commitment phrasing, not comprehensive factual verification.

## 8. Current Routing Configuration
Confirmed active configuration after reset:
- **Weights:** `semantic = 0.60`, `keyword = 0.20`, `industry = 0.15`, `feedback = 0.05`
- **Relevance Threshold:** `0.60` (`is_experimental = False`)
- **Max Recipients:** `20`
- **Subscription Override Policy:** `True`

## 9. Remaining Tasks (T6–T8)
- **Task T6 — Relevance Calibration, Evaluation and Scalability Benchmarks:** Create labeled `evaluation/datasets/development.json` and `held_out.json` (`>= 30` pairs), build and run `scripts/run_evaluation.py` (keyword baseline vs. hybrid relevance routing, Precision/Recall/F1, confusion matrix, error analysis, development threshold calibration), and run `scripts/benchmark_routing.py` (100, 500, 1,000 synthetic agents) persisting results to `evaluation_runs`.
- **Task T7/T8 — Final Verification, Security Review, Screenshots & Submission Preparation:** Complete final live + deterministic regression runs, capture UI screenshots, add architecture diagram and verified metrics/benchmarks to `README.md`, and complete the submission checklist prior to December 14, 2026 at 10:00 AM IST.

## 10. Exact Next Implementation Task
**Task T6 — Relevance Calibration, Evaluation and Scalability Benchmarks.**

## 11. Commands Required to Restart the Application
Do **not** delete `agentsphere.db` or `.demo_keys.json` if continuing with the preserved demo state:
```powershell
cd C:\Users\hoska\OneDrive\Desktop\AgentSphere\AgentSphere

# Terminal 1 — FastAPI Backend
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit Frontend (http://localhost:8501)
.venv\Scripts\streamlit.exe run frontend/streamlit_app.py --server.port 8501
```
Run automated deterministic tests anytime with:
```powershell
.venv\Scripts\pytest.exe -m "not live_llm" -v -p no:cacheprovider
```

## 12. Estimated Remaining Development Time
Approximately **2.5–3.5 hours** remaining (well within the 10-hour maximum development budget).
