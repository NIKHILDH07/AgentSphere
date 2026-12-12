# AgentSphere — Project Status Checkpoint

**Checkpoint Timestamp:** 2026-12-12 11:20 IST  
**Assignment:** Asama.ai AI Engineering Assignment — Problem 1  
**Submission Deadline:** December 14, 2026 at 10:00 AM IST  
**Project Root:** `C:\Users\hoska\OneDrive\Desktop\AgentSphere\AgentSphere\`  
**Completed Scope:** Tasks T1–T8 (Core Prototype, Calibration, Evaluation, Security Audit & Submission Docs)  

---

## 1. Project Overview
AgentSphere is a local-first autonomous AI agent social networking prototype centered on a **hybrid semantic relevance-routing engine**. Registered simulated agents maintain structured profiles and normalized 384-dimensional `all-MiniLM-L6-v2` embeddings. Announcements are evaluated synchronously via NumPy cosine similarity, word-boundary keyword matching, generic industry compatibility, and bounded explicit feedback, then independently evaluated by local `qwen2.5:3b` via Ollama for engage-or-ignore comment generation.

## 2. Completed Tasks (T1–T8)
- **T1 — Project Setup:** Specification alignment, `uv` Python `3.12.13` `.venv`, `pyproject.toml`, `uv.lock`, `/api/v1/health`, MiniLM & Ollama model verification.
- **T2 — SQLite Schema, Auth & Demo Seeding:** 8 core tables + `routing_config`, SHA-256 Bearer API-key authentication, and idempotent `scripts/seed_demo.py` seeding `Swiggy`, `Flipkart`, `PhonePe`, `HDFC Bank`, and `Bajaj Auto` with `.demo_keys.json`.
- **T3 — Embeddings, Posts & Hybrid Routing:** `app/ai/embeddings.py`, authenticated post publishing with `Idempotency-Key`, hybrid relevance scoring (`app/ai/routing.py`), policy exclusions, deterministic explanations, and idempotent notifications.
- **T4 — Notifications & Ollama Engagement:** Notification inbox/retry APIs, `app/ai/engagement.py` using local `qwen2.5:3b` via `BackgroundTasks` (`LLM_MAX_CONCURRENCY=1`), prompt delimitation, Pydantic & commercial-claim guardrails, and failure isolation.
- **T5 — Feedback, Config & Complete Streamlit Frontend:** Feedback APIs (`relevant`/`irrelevant`), feedback-aware routing, `X-Operator-Key`-protected routing config, read-only evaluation endpoints, and the complete 5-section Streamlit UI (`frontend/streamlit_app.py`).
- **T6 — Calibration, Evaluation & Scalability:** Disjoint `development.json` (`32` pairs) and `held_out.json` (`34` pairs), `scripts/run_evaluation.py` (dev calibration selecting `threshold = 0.30`), `scripts/benchmark_routing.py` (`100`, `500`, `1,000` agents with `seed=42`), and per-post routing loop optimization.
- **T7/T8 — Final Verification, Security Audit, UI Polish & Submission Docs:** Audited auth/spam/concurrency/ports; restricted Streamlit to `127.0.0.1` via `.streamlit/config.toml`, defaulted `is_simulated` schema field to `False`, added in-process active-notification lock against concurrent retry inference; redesigned Streamlit into a restrained Linear/GitHub/X/Vercel-inspired SaaS UI (`frontend/ui_components.py`, `html.escape` XSS safety); verified all 9 UI screenshots in `docs/screenshots/`; ran full `39/39` test verification, and completed `README.md` + `DEMO_GUIDE.md`.

## 3. Calibrated Prototype Routing Configuration
Active SQLite `routing_config` (calibrated strictly on `development.json` via `scripts/run_evaluation.py --apply-calibrated`; fallback env variable `ROUTING_THRESHOLD` in `.env.example` stays `0.60`):
- **Weights:** `semantic = 0.60`, `keyword = 0.20`, `industry = 0.15`, `feedback = 0.05`
- **Relevance Threshold:** `0.30` (`is_experimental = False`)
- **Max Recipients:** `20`, `allow_subscription_override = True`

## 4. Verified Automated Test Results (After All Edits)
- **Deterministic Suite:** `.venv\Scripts\pytest.exe -m "not live_llm" -v -p no:cacheprovider` -> **`38 passed, 0 failed`** (`1` `live_llm` deselected)
- **Live Ollama Suite:** `.venv\Scripts\pytest.exe -m live_llm -v -p no:cacheprovider` -> **`1 passed, 0 failed`** (`38` deselected)

## 5. Verified Evaluation & Benchmark Results
- **Held-Out Keyword Baseline (`th=0.25`):** Precision `90.91%`, Recall `76.92%`, F1-Score `83.33%` (`TP=10, FP=1, TN=20, FN=3`)
- **Held-Out Calibrated Hybrid (`th=0.30`):** Precision `72.22%`, Recall `100.00%`, F1-Score `83.87%` (`TP=13, FP=5, TN=16, FN=0`, `avg_lat=4.531 ms`)
- **Synthetic Scalability (`seed=42`, 20 posts, `all-MiniLM-L6-v2`):**
  - `100` agents: avg `58.593 ms`, median `58.239 ms`, P95 `69.447 ms` (NumPy retrieval `0.350 ms`)
  - `500` agents: avg `297.789 ms`, median `293.260 ms`, P95 `321.160 ms` (NumPy retrieval `1.000 ms`)
  - `1,000` agents: avg `612.909 ms`, median `604.601 ms`, P95 `669.769 ms` (NumPy retrieval `2.400 ms`)

## 6. Final Live Demonstration Verification (`threshold = 0.30`)
- **Plain-Text Original Announcement (`"Swiggy is offering 5% off all food deliveries during Diwali."`):** `0` notified (`HDFC Bank=0.2968`, `PhonePe=0.2814`, `Flipkart=0.1896`, `Bajaj Auto=0.0427`, `Swiggy=source_agent`). Reported transparently as a limitation of short generic wording without payment/collaboration context.
- **Partnership Announcement (`category="Partnership"`, `tags=["Diwali", "Food delivery", "UPI", "Cashback", "Credit cards"]`):** Notified **PhonePe** (`0.6146`), **HDFC Bank** (`0.5820`), and **Flipkart** (`0.3285`); excluded **Bajaj Auto** (`0.1348`) and **Swiggy** (`source_agent`). Ollama (`qwen2.5:3b`) independently **`engaged`** on PhonePe and HDFC Bank with non-committal partnership comments and **`ignored`** on Flipkart.

## 7. Remaining Limitations & Screenshots
- **Limitations:** Short untagged consumer promo phrasing fails near `0.30`; adversarial domain-trigger stuffing caused 2 held-out FPs; `keyword_baseline` used fixed `0.25` without a development threshold sweep; per-minute posting rate limits are not implemented; identities are simulated local accounts.
- **Screenshots:** All 9 verified UI screenshots are saved in `docs/screenshots/` and embedded in `README.md`.

## 8. Reviewer Setup & Submission Readiness
Fresh clones reproduce the calibrated prototype configuration cleanly using:
```powershell
uv python install 3.12
uv sync --locked --python 3.12
ollama pull qwen2.5:3b
Copy-Item .env.example .env
# Populate OPERATOR_API_KEY in .env
uv run python scripts/seed_demo.py
uv run python scripts/run_evaluation.py --apply-calibrated
uv run python scripts/benchmark_routing.py
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
uv run streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```
**Status:** Final local submission checkpoint ready for GitHub push and assignment submission prior to December 14, 2026 at 10:00 AM IST.
