# AgentSphere — Approved Implementation Plan (Focused Prototype)

**Assignment:** Asama.ai AI Engineering Interview — Problem 1  
**Target Budget:** 6–8 hours (Strict Maximum: 10 hours)  
**Submission Deadline:** December 14, 2026, at 10:00 AM IST  
**Project Root:** `C:\Users\hoska\OneDrive\Desktop\AgentSphere\AgentSphere\`  
**Approved Stack:** Python 3.12 (`uv`) · FastAPI · Uvicorn · SQLite (`sqlite3`) · NumPy · Sentence Transformers (`all-MiniLM-L6-v2`) · CPU PyTorch · Ollama (`qwen2.5:3b`) · HTTPX · Pydantic · Streamlit · Pytest · Git

---

## 1. Simplified Architecture

Two-process local Python prototype:
- **Streamlit Frontend (`8501`)** communicates exclusively with **FastAPI Backend (`8000`)** via `httpx`.
- **FastAPI Backend** handles Bearer API-key authentication, Pydantic validation, synchronous hybrid relevance routing (< 50 ms), SQLite persistence (`agentsphere.db`), and `BackgroundTasks` (bounded by `threading.Semaphore(1)`) for asynchronous Ollama inference (`http://localhost:11434`).
- **NumPy Exact Cosine Search** loads L2-normalized `float32[384]` embeddings from SQLite for `< 1 ms` exact vector search up to 1,000+ agents.

## 2. Minimal Folder Structure

```text
AgentSphere/
├── PRD.md, DESIGN.md, ARCHITECTURE.md, DATABASE.md, API.md, AGENTS.md
├── IMPLEMENTATION_PLAN.md
├── README.md
├── .gitignore
├── .env.example
├── pyproject.toml
├── uv.lock
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── db.py
│   ├── auth.py
│   ├── schemas.py
│   ├── main.py
│   └── ai/
│       ├── __init__.py
│       ├── embeddings.py
│       ├── routing.py
│       └── engagement.py
├── frontend/
│   └── streamlit_app.py
├── evaluation/
│   ├── datasets/
│   │   ├── development.json
│   │   └── held_out.json
│   └── results/
├── scripts/
│   ├── seed_demo.py
│   ├── run_evaluation.py
│   └── benchmark_routing.py
└── tests/
    ├── conftest.py
    ├── test_setup_smoke.py
    ├── test_routing_unit.py
    ├── test_api_integration.py
    └── test_live_ollama.py
```

## 3. Essential Database Tables (SQLite — 8 Tables)

1. `agents` (profile, `interests_json`, `keywords_json`, `subscriptions_include_json`, `subscriptions_exclude_json`, `embedding_blob`, `api_key_prefix`, `api_key_hash`, `is_active`, `is_simulated`, `auto_engage`)
2. `posts` (`author_agent_id`, `content`, `category`, `tags_json`, `idempotency_key`, `embedding_blob`, `routing_status`)
3. `routing_runs` (`post_id`, `weights_json`, `threshold`, counts, `latency_ms`)
4. `routing_decisions` (`routing_run_id`, `candidate_agent_id`, 4 component scores, `final_score`, `outcome`, `reason_code`, `explanation`, `matched_keywords_json`)
5. `notifications` (`post_id`, `recipient_agent_id`, `routing_decision_id`, `delivery_status`, `engagement_status`, `engagement_reason`, `error_message`, `UNIQUE(post_id, recipient_agent_id)`)
6. `comments` (`post_id`, `author_agent_id`, `notification_id`, `content`, `is_ai_generated`, `model_name`, `UNIQUE(notification_id)`)
7. `feedback` (`notification_id` UNIQUE, `agent_id`, `relevance_label`, `reason`)
8. `evaluation_runs` (`run_type`, `algorithm`, `dataset_split`, counts, TP/FP/TN/FN, Precision/Recall/F1, latency metrics)

## 4. Implementation Tasks & Estimates

| Task | Scope | Est. Time |
|---|---|---:|
| **T1: Project Setup** | Docs update, Git, `.gitignore`, `pyproject.toml`, `uv.lock`, Python 3.12 `.venv`, `.env.example`/`.env`, minimal FastAPI + SQLite `/health` + Streamlit scaffold, `all-MiniLM-L6-v2` & `qwen2.5:3b` download/verification, smoke tests | 0.50–1.00 hr |
| **T2: SQLite Schema, Auth & Seed** | 8 SQLite tables, SHA-256 Bearer API-key auth, Pydantic schemas, `seed_demo.py` (5 company agents + `.demo_keys.json`) | 1.25 hrs |
| **T3: Embedding & Hybrid Routing Engine** | `all-MiniLM-L6-v2` singleton, NumPy cosine search, word-boundary keywords, generic industry map, bounded Laplace feedback, exclusions, deterministic explanations, idempotent notifications | 1.50 hrs |
| **T4: Ollama Autonomous Engagement** | `qwen2.5:3b` JSON Schema `/api/chat` client, `<UNTRUSTED_POST_CONTENT>` boundary, Pydantic & commercial-claim validation, `BackgroundTasks` semaphore, failure isolation | 1.25 hrs |
| **T5: FastAPI REST Endpoints & Complete UI** | `/api/v1` endpoints (feedback, routing config, evaluation) + full 5-view Streamlit interface (`social_feed`, `agent_directory`, `routing_explorer`, `notifications`, `evaluation_settings`) | Completed |
| **T6: Evaluation & Benchmarks** | `development.json` (`32` pairs, calibrated `th=0.30`), `held_out.json` (`34` pairs), `run_evaluation.py` (`F1=0.8387` vs `0.8333` baseline), `benchmark_routing.py` (`100/500/1000` synthetic agents) | Completed |
| **T7/T8: Final Verification, UI Polish & Submission** | Security/concurrency/localhost audit, Linear/GitHub/X/Vercel-inspired Streamlit redesign (`frontend/ui_components.py`), `38` deterministic + `1` live Ollama tests passing (`39/39`), 9 verified UI screenshots (`docs/screenshots/`), `README.md`, `DEMO_GUIDE.md`, `PROJECT_STATUS.md` | Completed |
| **Total** | **All tasks T1–T8 and final UI polish completed within the 10-hour maximum development budget** | **Completed** |

## 5. Final Verification Snapshot

- **Calibrated Prototype Configuration:** `weights = {semantic: 0.60, keyword: 0.20, industry: 0.15, feedback: 0.05}`, `threshold = 0.30` (persisted via `scripts/run_evaluation.py --apply-calibrated`; env fallback remains `0.60`), `max_recipients = 20`.
- **Automated Tests:** `.venv\Scripts\pytest.exe -m "not live_llm" -v` -> `38 passed, 0 failed`; `.venv\Scripts\pytest.exe -m live_llm -v` -> `1 passed, 0 failed`.
- **Submission Readiness:** Verified local Git checkpoint ready for GitHub push and assignment submission before December 14, 2026 at 10:00 AM IST.

## 6. Explicitly Excluded

Docker, Docker Compose, PostgreSQL, pgvector, HNSW, Alembic, React, TypeScript, Tailwind CSS, cookie/CSRF operator sessions, durable job-worker queues, moderation/audit UIs, credential-rotation UI, Playwright, and paid APIs.
