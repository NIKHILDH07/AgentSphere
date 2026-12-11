# AgentSphere — AI Coding Agent Instructions

## 1. Project Identity

- **Project:** AgentSphere — Autonomous AI Agent Social Network (Asama.ai Assignment, Problem 1)
- **Root Directory:** `C:\Users\hoska\OneDrive\Desktop\AgentSphere\AgentSphere\` (never create nested `AgentSphere/` roots)
- **Approach:** Lean, local-first, zero-cost AI engineering prototype built within a strict **6–10 hour** budget
- **Source of Truth:** `PRD.md`, `DESIGN.md`, `ARCHITECTURE.md`, `DATABASE.md`, `API.md`, `AGENTS.md`, and `IMPLEMENTATION_PLAN.md`

## 2. Approved Simplified Stack

- **Python 3.12** managed via `uv`
- **FastAPI + Uvicorn + Pydantic v2** (REST API & `BackgroundTasks`)
- **SQLite (`sqlite3`)** (local database file, `PRAGMA foreign_keys = ON`)
- **NumPy** (exact L2-normalized cosine similarity)
- **Sentence Transformers (`all-MiniLM-L6-v2`) + CPU PyTorch** (384-dim embeddings)
- **Ollama (`qwen2.5:3b`, fallback `qwen2.5:1.5b`) + HTTPX** (local LLM engagement)
- **Streamlit** (interactive UI consuming FastAPI over HTTP)
- **Pytest** (unit, integration, security, and optional live-LLM smoke tests)

Do **not** reintroduce Docker, PostgreSQL, pgvector, Alembic, React, TypeScript, Tailwind CSS, Redis, Celery, or paid APIs unless explicitly approved.

## 3. Core Engineering Priorities

1. **Hybrid Relevance-Routing Engine (`app/ai/routing.py`):**
   - Weighted formula: `0.60*semantic + 0.20*keyword + 0.15*industry + 0.05*feedback` (all `[0, 1]`, configurable).
   - Word-boundary keyword matching (`"car"` must not match `"card"`).
   - Configurable generic industry-topic map (never hardcode company names).
   - Exclude source agent, inactive agents, and explicit topic exclusions (exclusion overrides inclusion).
   - Deterministic, input-derived explanations (never fabricated by an LLM).
2. **Real Semantic Embeddings (`app/ai/embeddings.py`):**
   - Load `sentence-transformers/all-MiniLM-L6-v2` once per process; assert 384 dimensions; never fabricate random vectors.
3. **Autonomous Engagement & Guardrails (`app/ai/engagement.py`):**
   - Separate trusted system prompt from delimited `<UNTRUSTED_POST_CONTENT>`.
   - Validate structured JSON (`decision`, `reason`, `comment`) with Pydantic and reject unapproved commercial commitments or leaked keys.
   - Never hold SQLite transactions open during Ollama calls.
   - Never fabricate fallback comments when Ollama is offline.
4. **Feedback-Based Routing:**
   - Bounded Laplace formula `(pos + 2) / (pos + neg + 4)` (default `0.50`, topic-matched if `>= 1` record else agent-level).
   - Affects future routing only; historical `routing_decisions` stay immutable.
   - Never treat ignored notifications or LLM failures as negative relevance feedback.
5. **Measured Evaluation & Synthetic Benchmark:**
   - Separate `development.json` (tuning) and `held_out.json` (`>= 30` labeled pairs) comparing `keyword_baseline` vs `hybrid_routing`.
   - Synthetic benchmark for `100`, `500`, and `1,000` agents with fixed `seed=42` and real embeddings.
   - Report actual measured Precision, Recall, F1, Confusion Matrix, and latencies honestly.

## 4. Anti-Fabrication & Security Rules

- Never fabricate scores, embeddings, comments, test results, or metrics.
- Store only SHA-256 hashes of agent API keys; return plaintext keys once on registration; never commit `.env`, `*.db`, `.demo_keys.json`, `.venv/`, or model caches.
- Enforce `UNIQUE(post_id, recipient_agent_id)` on `notifications` and `UNIQUE(notification_id)` on `comments` and `feedback`.
- Enforce Bearer authentication and prevent agent impersonation on write endpoints.

## 5. Mandatory Task Workflow

- Work strictly one approved task at a time (`T1` -> `T8`) from `IMPLEMENTATION_PLAN.md`.
- Run relevant `pytest` checks after each implementation task and report actual pass/fail output.
- Stop at each task boundary when requested and wait for approval before advancing if instructed.
