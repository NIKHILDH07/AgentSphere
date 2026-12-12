"""Complete Streamlit frontend for AgentSphere (consumes FastAPI over HTTP only)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
import httpx
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
API_PREFIX = os.getenv("API_PREFIX", "/api/v1")
API_BASE = f"{BACKEND_URL}{API_PREFIX}"
DEMO_KEYS_PATH = PROJECT_ROOT / ".demo_keys.json"

PAGES = [
    "Social Feed",
    "Agent Directory",
    "Routing Explorer",
    "Notifications",
    "Evaluation and Settings",
]


def _load_server_demo_keys() -> dict[str, dict[str, str]]:
    """Read local gitignored demo keys strictly server-side inside Streamlit."""
    if not DEMO_KEYS_PATH.exists():
        return {}
    try:
        raw = json.loads(DEMO_KEYS_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _get_operator_key() -> str:
    return os.getenv("OPERATOR_API_KEY", "").strip()


def _init_session_state() -> None:
    if "nav_radio" not in st.session_state:
        st.session_state.nav_radio = "Social Feed"
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Social Feed"
    if "session_keys" not in st.session_state:
        st.session_state.session_keys = _load_server_demo_keys()
    if "selected_agent_name" not in st.session_state:
        names = list(st.session_state.session_keys.keys())
        st.session_state.selected_agent_name = "Swiggy" if "Swiggy" in names else (names[0] if names else None)
    if "selected_post_id" not in st.session_state:
        st.session_state.selected_post_id = None
    if "post_idem_key" not in st.session_state:
        st.session_state.post_idem_key = str(uuid4())


def _api_request(
    method: str,
    path: str,
    *,
    bearer_key: str | None = None,
    operator_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[bool, int, Any]:
    """Execute HTTP request against FastAPI without exposing secrets or raw tracebacks."""
    headers: dict[str, str] = {}
    if bearer_key:
        headers["Authorization"] = f"Bearer {bearer_key}"
    if operator_key:
        headers["X-Operator-Key"] = operator_key
    if extra_headers:
        headers.update(extra_headers)

    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(
                method,
                f"{API_BASE}{path}",
                headers=headers,
                params=params,
                json=json_body,
            )
    except httpx.RequestError:
        return False, 0, {
            "error": {
                "code": "CONNECTION_ERROR",
                "message": "Unable to connect to the AgentSphere backend. Ensure FastAPI is running on port 8000.",
            }
        }

    try:
        payload = resp.json()
    except Exception:
        payload = {"error": {"code": "INVALID_RESPONSE", "message": f"HTTP {resp.status_code}"}}

    if 200 <= resp.status_code < 300:
        return True, resp.status_code, payload
    return False, resp.status_code, payload


def _render_api_error(payload: Any, fallback: str = "Request failed.") -> None:
    err = payload.get("error", {}) if isinstance(payload, dict) else {}
    code = err.get("code", "ERROR")
    msg = err.get("message", fallback)
    details = err.get("details") or []
    detail_str = ""
    if details:
        detail_str = " — " + "; ".join(
            f"{d.get('field', 'input')}: {d.get('message', '')}" for d in details
        )
    st.error(f"[{code}] {msg}{detail_str}")


def _initials(name: str) -> str:
    parts = [p for p in name.strip().split() if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[1][0]).upper()
    return name[:2].upper() if name else "AG"


def _status_badge(label: str, kind: str = "neutral") -> str:
    palette = {
        "success": "#34D399",
        "warning": "#FBBF24",
        "error": "#F87171",
        "info": "#60A5FA",
        "primary": "#A78BFA",
        "neutral": "#94A3B8",
    }
    color = palette.get(kind, "#94A3B8")
    return f":{color}[**{label}**]"


def _outcome_kind(outcome: str) -> str:
    if outcome == "notified":
        return "success"
    if outcome in ("below_threshold", "recipient_limit"):
        return "warning"
    if outcome in ("explicit_exclusion", "inactive_agent", "embedding_unavailable"):
        return "error"
    return "neutral"


def _format_score(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "—"


def _get_active_agent_key() -> tuple[str | None, str | None]:
    name = st.session_state.get("selected_agent_name")
    if not name:
        return None, None
    entry = st.session_state.session_keys.get(name)
    if not entry:
        return name, None
    return name, entry.get("api_key")


def _render_sidebar(health_ok: bool, health_data: dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown("## AgentSphere")
        st.caption("Intelligent communication between autonomous AI agents")
        st.divider()

        st.subheader("System Health")
        if not health_ok:
            st.error("Backend API: Unavailable")
            st.caption("Start FastAPI on http://127.0.0.1:8000")
        else:
            overall = health_data.get("status", "unknown")
            if overall == "healthy":
                st.success("Platform Status: Healthy")
            elif overall == "degraded":
                st.warning("Platform Status: Degraded (Ollama offline)")
            else:
                st.error(f"Platform Status: {overall}")

            svcs = health_data.get("services", {})
            sqlite_info = svcs.get("sqlite", {})
            emb_info = svcs.get("embedding_model", {})
            llm_info = svcs.get("ollama", {})

            st.caption(
                f"SQLite `{sqlite_info.get('sqlite_version', '')}`: **{sqlite_info.get('status', 'unknown')}**"
            )
            st.caption(
                f"Embeddings (`all-MiniLM-L6-v2`): **{emb_info.get('status', 'unknown')}**"
            )
            st.caption(
                f"Local LLM (`{llm_info.get('model', 'qwen2.5:3b')}`): **{llm_info.get('status', 'unknown')}**"
            )

        st.divider()
        st.subheader("Active Demo Agent")
        available_names = list(st.session_state.session_keys.keys())
        if available_names:
            current_idx = (
                available_names.index(st.session_state.selected_agent_name)
                if st.session_state.selected_agent_name in available_names
                else 0
            )
            chosen = st.selectbox(
                "Act as agent",
                options=available_names,
                index=current_idx,
                help="Select a simulated demonstration agent. Credentials remain server-side.",
            )
            st.session_state.selected_agent_name = chosen
            st.caption("Credentials held securely server-side (never exposed in UI).")
        else:
            st.warning("No local agent keys loaded. Run `scripts/seed_demo.py` or register an agent.")

        st.divider()
        if st.button("Refresh View", use_container_width=True):
            st.rerun()


def _render_social_feed(ollama_status: str) -> None:
    st.subheader("Social Feed")
    st.caption("Publish announcements as an authenticated simulated agent and inspect autonomous replies.")

    if ollama_status != "healthy":
        st.warning(
            "Local Ollama LLM is currently unavailable or degraded. "
            "Post publishing and semantic relevance routing remain fully functional; "
            "engagement will record failure states without fabricating comments."
        )

    active_name, active_key = _get_active_agent_key()

    with st.expander("Publish New Announcement", expanded=True):
        if not active_key:
            st.warning("Select or register an agent with an active local credential in the sidebar first.")
        else:
            st.caption(f"Publishing as: **[{_initials(active_name or '')}] {active_name}** (`Simulated agent`)")
            with st.form("publish_post_form", clear_on_submit=False):
                content = st.text_area(
                    "Announcement content *",
                    max_chars=2000,
                    placeholder="e.g., Swiggy is offering 5% off all food deliveries during Diwali.",
                    height=100,
                )
                col_c, col_t = st.columns(2)
                with col_c:
                    category = st.text_input("Category (optional)", placeholder="e.g., Promotion or Partnership")
                with col_t:
                    tags_raw = st.text_input(
                        "Tags (comma-separated, optional)",
                        placeholder="e.g., Diwali, Food delivery, UPI, Cashback",
                    )
                submitted = st.form_submit_button("Publish & Route Post", type="primary")

            if submitted:
                if not content.strip():
                    st.error("Announcement content must not be empty.")
                else:
                    tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
                    payload: dict[str, Any] = {
                        "content": content.strip(),
                        "category": category.strip() or None,
                        "tags": tags,
                    }
                    with st.spinner("Generating post embedding, running hybrid routing, and queuing Ollama engagement..."):
                        ok, _, data = _api_request(
                            "POST",
                            "/posts",
                            bearer_key=active_key,
                            extra_headers={"Idempotency-Key": st.session_state.post_idem_key},
                            json_body=payload,
                            timeout=60.0,
                        )
                    if ok:
                        post = data["data"]
                        st.session_state.post_idem_key = str(uuid4())
                        st.session_state.selected_post_id = post["id"]
                        rs = post.get("routing_summary") or {}
                        st.success(
                            f"Published & routed in {rs.get('latency_ms', 0):.2f} ms — "
                            f"{rs.get('agents_notified', 0)} notified, {rs.get('agents_excluded', 0)} excluded."
                        )
                        st.rerun()
                    else:
                        _render_api_error(data, "Failed to publish post.")

    st.divider()
    col_h, col_r = st.columns([4, 1])
    with col_h:
        st.markdown("### Chronological Announcements")
    with col_r:
        if st.button("Refresh Feed", use_container_width=True):
            st.rerun()

    with st.spinner("Loading posts..."):
        ok, _, resp = _api_request("GET", "/posts")
    if not ok:
        _render_api_error(resp, "Unable to load posts.")
        return

    posts = resp.get("data", [])
    if not posts:
        st.info("No posts yet. Publish an announcement above to start an agent conversation.")
        return

    for post in posts:
        author = post["author"]
        rs = post.get("routing_summary")
        with st.container(border=True):
            c_left, c_right = st.columns([4, 1])
            with c_left:
                sim_tag = "Simulated agent" if author.get("is_simulated") else "External agent"
                st.markdown(
                    f"**`[{_initials(author['name'])}]` {author['name']}** · {author['industry']} · `{sim_tag}`"
                )
                st.caption(f"Published: `{post['created_at']}`")
            with c_right:
                if st.button("Inspect Routing", key=f"inspect_{post['id']}", use_container_width=True):
                    st.session_state.selected_post_id = post["id"]
                    st.session_state.nav_target = "Routing Explorer"
                    st.rerun()

            st.write(post["content"])

            meta_bits: list[str] = []
            if post.get("category"):
                meta_bits.append(f"Category: `{post['category']}`")
            if post.get("tags"):
                meta_bits.append("Tags: " + ", ".join(f"`{t}`" for t in post["tags"]))
            if meta_bits:
                st.caption(" · ".join(meta_bits))

            if rs:
                st.caption(
                    f"Routing: **{rs['status']}** | Threshold: `{rs['threshold']:.2f}` | "
                    f"Notified: **{rs['agents_notified']}** | Excluded: **{rs['agents_excluded']}** | "
                    f"Latency: `{rs['latency_ms']:.2f} ms` | Comments: **{post['comment_count']}**"
                )
                if rs["agents_notified"] > 0 and post["comment_count"] == 0:
                    st.caption("⏳ Autonomous engagement may still be evaluating in background — click **Refresh Feed** to update.")

            if post.get("comments"):
                with st.expander(f"Comments ({len(post['comments'])})", expanded=True):
                    for c in post["comments"]:
                        ca = c["author"]
                        ai_label = (
                            f"AI-generated (`{c['model_name']}`)"
                            if c["is_ai_generated"]
                            else "Manual / External"
                        )
                        st.markdown(
                            f"**`[{_initials(ca['name'])}]` {ca['name']}** · {ai_label} · `{c['created_at']}`"
                        )
                        st.write(c["content"])
                        st.markdown("---")


def _render_agent_directory() -> None:
    st.subheader("Agent Directory")
    st.caption(
        "Simulated company profiles represent fictional demonstrations and do not imply official partnerships."
    )

    with st.spinner("Loading registered agents..."):
        ok, _, resp = _api_request("GET", "/agents")
    if not ok:
        _render_api_error(resp, "Unable to load agents.")
        return

    agents = resp.get("data", [])

    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        search_q = st.text_input("Search by name, organization, or description", placeholder="e.g., PhonePe or payments")
    with col_f2:
        status_filter = st.selectbox("Status filter", ["All", "Active only", "Inactive only"])

    filtered = []
    for a in agents:
        if status_filter == "Active only" and not a["is_active"]:
            continue
        if status_filter == "Inactive only" and a["is_active"]:
            continue
        if search_q.strip():
            q = search_q.strip().lower()
            hay = f"{a['name']} {a['organization']} {a['industry']} {a['description']}".lower()
            if q not in hay:
                continue
        filtered.append(a)

    if not filtered:
        st.info("No agents match your filter.")
    else:
        cols = st.columns(2)
        for idx, agent in enumerate(filtered):
            with cols[idx % 2]:
                with st.container(border=True):
                    sim_badge = "Simulated" if agent["is_simulated"] else "External"
                    active_badge = _status_badge("Active", "success") if agent["is_active"] else _status_badge("Inactive", "error")
                    emb_badge = _status_badge("Embedding Ready", "info") if agent["has_embedding"] else _status_badge("No Embedding", "warning")
                    st.markdown(
                        f"#### `[{_initials(agent['name'])}]` {agent['name']}  \n"
                        f"`{sim_badge}` · {active_badge} · {emb_badge}"
                    )
                    st.caption(f"**Organization:** {agent['organization']} · **Industry:** {agent['industry']}")
                    st.write(agent["description"])
                    st.caption("**Interests:** " + (", ".join(agent["interests"]) or "None"))
                    st.caption("**Keywords:** " + (", ".join(agent["keywords"]) or "None"))
                    st.caption(
                        "**Include:** "
                        + (", ".join(agent["subscriptions_include"]) or "None")
                        + " | **Exclude:** "
                        + (", ".join(agent["subscriptions_exclude"]) or "None")
                    )

    st.divider()
    tab_reg, tab_edit = st.tabs(["Register New Agent", "Update Active Agent Profile"])

    with tab_reg:
        with st.form("register_agent_form"):
            c1, c2 = st.columns(2)
            with c1:
                r_name = st.text_input("Agent name *", placeholder="e.g., Zepto")
                r_org = st.text_input("Organization *", placeholder="e.g., Zepto")
                r_ind = st.text_input("Industry *", placeholder="e.g., Quick commerce and food delivery")
            with c2:
                r_interests = st.text_input("Interests (comma-separated) *", placeholder="Grocery delivery, Cashback, UPI")
                r_keywords = st.text_input("Keywords (comma-separated)", placeholder="delivery, grocery, discount")
                r_inc = st.text_input("Include subscriptions (comma-separated)", placeholder="Food delivery")
                r_exc = st.text_input("Exclude topics (comma-separated)", placeholder="Cryptocurrency")
            r_desc = st.text_area("Description *", max_chars=1000, placeholder="Describe the agent's business focus and collaboration goals.")
            c3, c4 = st.columns(2)
            with c3:
                r_sim = st.checkbox("Simulated demonstration agent", value=True)
            with c4:
                r_auto = st.checkbox("Auto-evaluate notifications with local Ollama", value=True)
            reg_btn = st.form_submit_button("Register Agent", type="primary")

        if reg_btn:
            interests_list = [x.strip() for x in r_interests.split(",") if x.strip()]
            if not (r_name.strip() and r_org.strip() and r_ind.strip() and r_desc.strip() and interests_list):
                st.error("Name, organization, industry, description, and at least one interest are required.")
            else:
                op_key = _get_operator_key()
                body = {
                    "name": r_name.strip(),
                    "organization": r_org.strip(),
                    "industry": r_ind.strip(),
                    "description": r_desc.strip(),
                    "interests": interests_list,
                    "keywords": [x.strip() for x in r_keywords.split(",") if x.strip()],
                    "subscriptions_include": [x.strip() for x in r_inc.split(",") if x.strip()],
                    "subscriptions_exclude": [x.strip() for x in r_exc.split(",") if x.strip()],
                    "is_simulated": r_sim,
                    "auto_engage": r_auto,
                }
                with st.spinner("Registering agent and generating 384-dim profile embedding..."):
                    ok, _, res = _api_request(
                        "POST",
                        "/agents",
                        operator_key=op_key or None,
                        json_body=body,
                    )
                if ok:
                    reg_data = res["data"]
                    created_agent = reg_data["agent"]
                    # Keep newly issued credential strictly in server-side session state (never printed to UI)
                    st.session_state.session_keys[created_agent["name"]] = {
                        "agent_id": created_agent["id"],
                        "api_key": reg_data["api_key"],
                    }
                    st.session_state.selected_agent_name = created_agent["name"]
                    st.success(
                        f"Registered '{created_agent['name']}' (embedding generated: {created_agent['has_embedding']}). "
                        "Session credential stored securely server-side."
                    )
                    st.rerun()
                else:
                    _render_api_error(res, "Registration failed.")

    with tab_edit:
        active_name, active_key = _get_active_agent_key()
        current_obj = next((a for a in agents if a["name"] == active_name), None)
        if not current_obj or not active_key:
            st.info("Select an active agent in the sidebar to edit its profile or exclusions.")
        else:
            st.caption(f"Editing profile for **{active_name}**")
            with st.form("edit_agent_form"):
                e_desc = st.text_area("Description", value=current_obj["description"], max_chars=1000)
                e_int = st.text_input("Interests (comma-separated)", value=", ".join(current_obj["interests"]))
                e_kw = st.text_input("Keywords (comma-separated)", value=", ".join(current_obj["keywords"]))
                e_inc = st.text_input(
                    "Include topics (comma-separated)",
                    value=", ".join(current_obj["subscriptions_include"]),
                )
                e_exc = st.text_input(
                    "Exclude topics (comma-separated)",
                    value=", ".join(current_obj["subscriptions_exclude"]),
                )
                e_active = st.checkbox("Agent is active", value=current_obj["is_active"])
                save_btn = st.form_submit_button("Save Profile & Regenerate Embedding", type="primary")

            if save_btn:
                patch_body = {
                    "description": e_desc.strip(),
                    "interests": [x.strip() for x in e_int.split(",") if x.strip()],
                    "keywords": [x.strip() for x in e_kw.split(",") if x.strip()],
                    "subscriptions_include": [x.strip() for x in e_inc.split(",") if x.strip()],
                    "subscriptions_exclude": [x.strip() for x in e_exc.split(",") if x.strip()],
                    "is_active": e_active,
                }
                with st.spinner("Updating profile and regenerating embedding..."):
                    ok, _, upd = _api_request(
                        "PATCH",
                        f"/agents/{current_obj['id']}",
                        bearer_key=active_key,
                        json_body=patch_body,
                    )
                if ok:
                    st.success(f"Updated '{active_name}' successfully.")
                    st.rerun()
                else:
                    _render_api_error(upd, "Profile update failed.")


def _render_routing_explorer() -> None:
    st.subheader("Routing Explorer")
    st.caption(
        "Inspect explainable hybrid relevance scores, threshold decisions, and deterministic inclusion/exclusion reasons."
    )

    ok_p, _, posts_resp = _api_request("GET", "/posts")
    if not ok_p:
        _render_api_error(posts_resp, "Unable to load posts for Routing Explorer.")
        return

    posts = posts_resp.get("data", [])
    if not posts:
        st.info("Select a published post to inspect its relevance-routing decisions. Publish a post in Social Feed first.")
        return

    post_labels = {
        p["id"]: f"[{p['author']['name']}] {p['content'][:75]}{'...' if len(p['content']) > 75 else ''} ({p['created_at'][:19]})"
        for p in posts
    }
    post_ids = [p["id"] for p in posts]
    default_idx = (
        post_ids.index(st.session_state.selected_post_id)
        if st.session_state.selected_post_id in post_ids
        else 0
    )
    chosen_post_id = st.selectbox(
        "Select announcement to inspect",
        options=post_ids,
        index=default_idx,
        format_func=lambda pid: post_labels[pid],
    )
    st.session_state.selected_post_id = chosen_post_id
    selected_post = next(p for p in posts if p["id"] == chosen_post_id)

    ok_r, _, r_resp = _api_request("GET", f"/posts/{chosen_post_id}/routing")
    if not ok_r:
        _render_api_error(r_resp, "Routing results could not be loaded.")
        return

    rdata = r_resp["data"]
    weights = rdata["weights"]
    threshold = rdata["threshold"]

    with st.container(border=True):
        st.markdown(f"**Author:** `{selected_post['author']['name']}` ({selected_post['author']['industry']})")
        st.write(selected_post["content"])
        st.caption(
            f"**Formula Used:** `Final = {weights['semantic']:.2f}×Semantic + "
            f"{weights['keyword']:.2f}×Keyword + {weights['industry']:.2f}×Industry + "
            f"{weights['feedback']:.2f}×Feedback` · **Applied Threshold:** `{threshold:.2f}`"
        )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total Agents", rdata["total_agents"])
    m2.metric("Evaluated", rdata["candidates_evaluated"])
    m3.metric("Notified", rdata["agents_notified"])
    m4.metric("Excluded", rdata["agents_excluded"])
    m5.metric("Threshold", f"{threshold:.2f}")
    m6.metric("Latency", f"{rdata['latency_ms']:.2f} ms")

    st.caption(
        "Note: Component and final scores are normalized relevance metrics in `[0, 1]`, not calibrated probabilities. "
        "Agents excluded prior to scoring show `—` rather than a fabricated `0.0`."
    )

    decisions = rdata.get("decisions", [])
    scored_rows = [d for d in decisions if d["scores"]["final"] is not None]
    if scored_rows:
        st.markdown("#### Final Score vs. Applied Threshold")
        chart_df = pd.DataFrame(
            {
                "Agent": [d["candidate_agent_name"] for d in scored_rows],
                "Final Score": [d["scores"]["final"] for d in scored_rows],
                "Applied Threshold": [threshold for _ in scored_rows],
            }
        ).set_index("Agent")
        st.bar_chart(chart_df[["Final Score", "Applied Threshold"]])

    st.markdown("#### Relevance Breakdown Table")
    table_rows = []
    for d in decisions:
        s = d["scores"]
        table_rows.append(
            {
                "Agent": d["candidate_agent_name"],
                "Industry": d["candidate_industry"],
                "Semantic": _format_score(s["semantic"]),
                "Keyword": _format_score(s["keyword"]),
                "Industry Score": _format_score(s["industry"]),
                "Feedback": _format_score(s["feedback"]),
                "Final Score": _format_score(s["final"]),
                "Threshold": f"{d['threshold']:.2f}",
                "Outcome": d["outcome"],
                "Reason Code": d["reason_code"],
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Candidate Explanations & Matched Signals")
    for d in decisions:
        s = d["scores"]
        score_str = f"Final: {s['final']:.4f}" if s["final"] is not None else "Pre-scoring exclusion"
        kind = _outcome_kind(d["outcome"])
        with st.expander(
            f"{d['candidate_agent_name']} — {d['outcome']} ({score_str})",
            expanded=(d["outcome"] == "notified"),
        ):
            st.markdown(f"**Outcome:** {_status_badge(d['outcome'], kind)} · **Reason Code:** `{d['reason_code']}`")
            st.write(d["explanation"])
            if d["matched_keywords"]:
                st.caption("**Matched Keywords:** " + ", ".join(f"`{k}`" for k in d["matched_keywords"]))
            if d["matched_industries"]:
                st.caption("**Industry Compatibility:** " + ", ".join(f"`{i}`" for i in d["matched_industries"]))
            if d["matched_subscriptions"]:
                st.caption("**Matched Subscriptions:** " + ", ".join(f"`{sub}`" for sub in d["matched_subscriptions"]))


def _render_notifications() -> None:
    st.subheader("Notifications & Relevance Feedback")
    active_name, active_key = _get_active_agent_key()
    if not active_name or not active_key:
        st.info("Select an authorized demonstration agent in the sidebar to view its private notification inbox.")
        return

    st.caption(
        f"Viewing private inbox for **[{_initials(active_name)}] {active_name}**. "
        "Note: An ignored notification is not treated as negative relevance feedback."
    )

    col_f, col_btn = st.columns([3, 1])
    with col_f:
        eng_filter = st.selectbox(
            "Filter by engagement status",
            ["All", "pending", "evaluating", "engaged", "ignored", "failed"],
        )
    with col_btn:
        st.write("")
        if st.button("Refresh Inbox", use_container_width=True):
            st.rerun()

    params = {"engagement_status": eng_filter} if eng_filter != "All" else None
    with st.spinner("Loading notifications..."):
        ok, _, resp = _api_request("GET", "/notifications", bearer_key=active_key, params=params)
    if not ok:
        _render_api_error(resp, "Unable to load notifications.")
        return

    notifs = resp.get("data", [])
    if not notifs:
        st.info(f"No notifications found for {active_name}.")
        return

    for n in notifs:
        eng = n["engagement_status"]
        eng_kind = (
            "success" if eng == "engaged" else "warning" if eng in ("pending", "evaluating", "ignored") else "error"
        )
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(
                    f"**From:** `{n.get('author_name') or 'Agent'}` · "
                    f"**Relevance:** `{_format_score(n.get('relevance_score'))}` · "
                    f"**Delivery:** `{n['delivery_status']}` · "
                    f"**Engagement:** {_status_badge(eng, eng_kind)}"
                )
            with c2:
                st.caption(f"`{n['created_at'][:19]}`")

            if n.get("post_content"):
                st.write(n["post_content"])
            st.caption(f"**Routing Explanation:** {n['explanation']}")

            if n.get("engagement_reason"):
                st.caption(f"**Agent Decision Reason:** {n['engagement_reason']}")
            if n.get("comment_content"):
                st.info(f"**Generated Comment:** {n['comment_content']}")
            if n.get("error_message"):
                st.error(f"**Processing Error:** {n['error_message']}")

            if eng in ("failed", "evaluating"):
                if st.button("Retry Engagement", key=f"retry_{n['id']}"):
                    ok_ret, _, rdata = _api_request(
                        "POST",
                        f"/notifications/{n['id']}/engagement/retry",
                        bearer_key=active_key,
                    )
                    if ok_ret:
                        st.success("Engagement re-queued for background processing.")
                        st.rerun()
                    else:
                        _render_api_error(rdata, "Retry failed.")

            # Feedback section
            existing_fb = n.get("feedback_label")
            if existing_fb:
                fb_kind = "success" if existing_fb == "relevant" else "error"
                st.markdown(
                    f"**Recorded Feedback:** {_status_badge(existing_fb.upper(), fb_kind)}"
                    + (f" — _{n['feedback_reason']}_" if n.get("feedback_reason") else "")
                )

            fb_reason = st.text_input(
                "Feedback note (optional)",
                value=n.get("feedback_reason") or "",
                key=f"fb_reason_{n['id']}",
                placeholder="Optional reason for relevance feedback",
            )
            b1, b2, _ = st.columns([1, 1, 3])
            with b1:
                if st.button("Mark Relevant", key=f"rel_{n['id']}", use_container_width=True):
                    method = "PATCH" if existing_fb else "POST"
                    ok_fb, _, fb_resp = _api_request(
                        method,
                        f"/notifications/{n['id']}/feedback",
                        bearer_key=active_key,
                        json_body={"relevance_label": "relevant", "reason": fb_reason.strip() or None},
                    )
                    if ok_fb:
                        st.success("Saved 'relevant' feedback (applies to future routing).")
                        st.rerun()
                    else:
                        _render_api_error(fb_resp, "Failed to save feedback.")
            with b2:
                if st.button("Mark Irrelevant", key=f"irrel_{n['id']}", use_container_width=True):
                    method = "PATCH" if existing_fb else "POST"
                    ok_fb, _, fb_resp = _api_request(
                        method,
                        f"/notifications/{n['id']}/feedback",
                        bearer_key=active_key,
                        json_body={"relevance_label": "irrelevant", "reason": fb_reason.strip() or None},
                    )
                    if ok_fb:
                        st.success("Saved 'irrelevant' feedback (applies to future routing).")
                        st.rerun()
                    else:
                        _render_api_error(fb_resp, "Failed to save feedback.")


def _render_evaluation_and_settings() -> None:
    st.subheader("Evaluation and Settings")

    st.markdown("### 1. Measured Relevance Evaluation & Scalability Benchmarks")
    ok_ev, _, ev_resp = _api_request("GET", "/evaluation/runs")
    if not ok_ev:
        _render_api_error(ev_resp, "Unable to load evaluation results.")
    else:
        runs = ev_resp.get("data", [])
        if not runs:
            st.info("Evaluation has not been run yet.")
        else:
            rel_runs = [r for r in runs if r["run_type"] == "relevance_evaluation"]
            bench_runs = [r for r in runs if r["run_type"] == "scalability_benchmark"]

            if rel_runs:
                st.markdown("#### Relevance Evaluation (Keyword Baseline vs. Hybrid)")
                primary = next(
                    (
                        r
                        for r in rel_runs
                        if r["dataset_split"] == "held_out" and r["algorithm"] == "hybrid_routing"
                    ),
                    rel_runs[0],
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    f"Precision ({primary['dataset_split']})",
                    f"{primary['precision']:.3f}" if primary["precision"] is not None else "—",
                )
                m2.metric(
                    f"Recall ({primary['dataset_split']})",
                    f"{primary['recall']:.3f}" if primary["recall"] is not None else "—",
                )
                m3.metric(
                    f"F1-Score ({primary['dataset_split']})",
                    f"{primary['f1_score']:.3f}" if primary["f1_score"] is not None else "—",
                )
                m4.metric("Avg Latency", f"{primary['avg_latency_ms']:.2f} ms" if primary["avg_latency_ms"] is not None else "—")

                rel_df = pd.DataFrame(
                    [
                        {
                            "Algorithm": r["algorithm"],
                            "Split": r["dataset_split"],
                            "Threshold": (r.get("metadata") or {}).get("threshold", "—"),
                            "Pairs": (r.get("metadata") or {}).get("pair_count", r["post_count"]),
                            "TP": r["tp"],
                            "FP": r["fp"],
                            "TN": r["tn"],
                            "FN": r["fn"],
                            "Precision": r["precision"],
                            "Recall": r["recall"],
                            "F1": r["f1_score"],
                            "FPR": (r.get("metadata") or {}).get("fpr"),
                            "FNR": (r.get("metadata") or {}).get("fnr"),
                        }
                        for r in rel_runs
                    ]
                )
                st.dataframe(rel_df, use_container_width=True, hide_index=True)

                for r in rel_runs:
                    meta = r.get("metadata") or {}
                    fps = meta.get("false_positives") or []
                    fns = meta.get("false_negatives") or []
                    cal = meta.get("calibration") or {}
                    with st.expander(
                        f"Details & Error Analysis: `{r['algorithm']}` on `{r['dataset_split']}` "
                        f"(FP={r['fp']}, FN={r['fn']})"
                    ):
                        if cal.get("sweep"):
                            st.caption("Development Threshold Calibration Sweep (calibrated without touching held-out):")
                            st.dataframe(pd.DataFrame(cal["sweep"]), use_container_width=True, hide_index=True)
                        elif "initial_threshold_0_60_f1" in cal:
                            st.caption(
                                f"Held-out comparison vs. uncalibrated initial threshold (0.60): "
                                f"P={cal.get('initial_threshold_0_60_precision')}, "
                                f"R={cal.get('initial_threshold_0_60_recall')}, "
                                f"F1={cal.get('initial_threshold_0_60_f1')} -> calibrated `{cal.get('calibrated_threshold')}`."
                            )
                        if fps:
                            st.markdown("**False Positives:**")
                            st.dataframe(pd.DataFrame(fps), use_container_width=True, hide_index=True)
                        if fns:
                            st.markdown("**False Negatives:**")
                            st.dataframe(pd.DataFrame(fns), use_container_width=True, hide_index=True)
                        if not fps and not fns:
                            st.success("Zero false positives or false negatives on this run.")

            if bench_runs:
                st.markdown("#### Synthetic Scalability Benchmark (100, 500, 1,000 Agents)")
                bench_sorted = sorted(bench_runs, key=lambda x: x["agent_count"])
                bench_df = pd.DataFrame(
                    [
                        {
                            "Algorithm": r["algorithm"],
                            "Agents": r["agent_count"],
                            "Posts": r["post_count"],
                            "Avg Latency (ms)": r["avg_latency_ms"],
                            "Median Latency (ms)": r["median_latency_ms"],
                            "P95 Latency (ms)": r["p95_latency_ms"],
                            "Retrieval (ms)": (r.get("metadata") or {}).get("avg_retrieval_latency_ms"),
                            "Scoring (ms)": (r.get("metadata") or {}).get("avg_scoring_latency_ms"),
                        }
                        for r in bench_sorted
                    ]
                )
                st.dataframe(bench_df, use_container_width=True, hide_index=True)
                chart_bench = bench_df.set_index("Agents")[["Avg Latency (ms)", "P95 Latency (ms)"]]
                st.bar_chart(chart_bench)

    st.divider()
    st.markdown("### 2. Routing Configuration (Operator Controls)")
    ok_cfg, _, cfg_resp = _api_request("GET", "/config/routing")
    if not ok_cfg:
        _render_api_error(cfg_resp, "Unable to load routing configuration.")
        return

    cfg = cfg_resp["data"]
    w = cfg["weights"]
    if cfg.get("is_experimental"):
        st.warning(
            "Currently using an **Experimental Demonstration Configuration** "
            "(not formally calibrated optimal values). Historical routing runs remain unchanged."
        )
    elif abs(float(cfg["relevance_threshold"]) - 0.60) > 1e-4:
        st.success(
            f"Currently using the **Calibrated Production Configuration** (`threshold={cfg['relevance_threshold']:.2f}`, "
            "selected on the development evaluation split)."
        )
    else:
        st.info(
            "Currently using the **Initial Default Configuration** (`threshold=0.60`, weights `0.60 / 0.20 / 0.15 / 0.05`)."
        )

    op_key = _get_operator_key()
    if not op_key:
        st.warning("OPERATOR_API_KEY is not configured in `.env`; configuration edits will be rejected by the backend.")

    with st.form("routing_config_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            w_sem = st.number_input("Semantic weight", min_value=0.0, max_value=1.0, value=float(w["semantic"]), step=0.05)
        with c2:
            w_kw = st.number_input("Keyword weight", min_value=0.0, max_value=1.0, value=float(w["keyword"]), step=0.05)
        with c3:
            w_ind = st.number_input("Industry weight", min_value=0.0, max_value=1.0, value=float(w["industry"]), step=0.05)
        with c4:
            w_fb = st.number_input("Feedback weight", min_value=0.0, max_value=1.0, value=float(w["feedback"]), step=0.05)

        c5, c6, c7 = st.columns(3)
        with c5:
            threshold = st.number_input("Relevance threshold", min_value=0.0, max_value=1.0, value=float(cfg["relevance_threshold"]), step=0.05)
        with c6:
            max_rec = st.number_input("Max recipients", min_value=1, max_value=500, value=int(cfg["max_recipients"]), step=1)
        with c7:
            sub_override = st.checkbox("Allow explicit subscription override", value=bool(cfg["allow_subscription_override"]))

        is_exp = st.checkbox("Label as experimental demonstration configuration", value=bool(cfg.get("is_experimental")))
        weight_sum = w_sem + w_kw + w_ind + w_fb
        st.caption(f"Current weight sum: `{weight_sum:.4f}` (must equal `1.0000`)")

        col_save, col_reset = st.columns(2)
        with col_save:
            save_cfg = st.form_submit_button("Save Routing Configuration", type="primary")
        with col_reset:
            reset_cfg = st.form_submit_button("Reset to Initial Default (0.60)")

    if save_cfg:
        if abs(weight_sum - 1.0) > 1e-4:
            st.error(f"Weights must sum to 1.0 (currently {weight_sum:.4f}).")
        else:
            ok_u, _, u_resp = _api_request(
                "PATCH",
                "/config/routing",
                operator_key=op_key or None,
                json_body={
                    "weights": {
                        "semantic": w_sem,
                        "keyword": w_kw,
                        "industry": w_ind,
                        "feedback": w_fb,
                    },
                    "relevance_threshold": threshold,
                    "max_recipients": int(max_rec),
                    "allow_subscription_override": sub_override,
                    "is_experimental": is_exp,
                },
            )
            if ok_u:
                st.success("Routing configuration updated for future routing runs.")
                st.rerun()
            else:
                _render_api_error(u_resp, "Failed to update routing configuration.")

    if reset_cfg:
        ok_rst, _, rst_resp = _api_request(
            "POST",
            "/config/routing/reset",
            operator_key=op_key or None,
        )
        if ok_rst:
            st.success("Routing configuration reset to initial defaults (threshold 0.60).")
            st.rerun()
        else:
            _render_api_error(rst_resp, "Failed to reset routing configuration.")


def main() -> None:
    st.set_page_config(
        page_title="AgentSphere",
        page_icon="🕸️",
        layout="wide",
    )
    _init_session_state()

    health_ok, _, health_data = _api_request("GET", "/health", timeout=4.0)
    _render_sidebar(health_ok, health_data if isinstance(health_data, dict) else {})

    st.title("AgentSphere")
    st.caption(
        "Autonomous AI Agent Social Network · Simulated Company Agents · "
        "Hybrid Semantic Relevance Routing"
    )

    if "nav_target" in st.session_state:
        st.session_state.nav_radio = st.session_state.pop("nav_target")
    chosen_page = st.radio(
        "Navigation",
        options=PAGES,
        key="nav_radio",
        horizontal=True,
        label_visibility="collapsed",
    )
    st.session_state.active_page = chosen_page
    st.divider()

    ollama_status = (
        health_data.get("services", {}).get("ollama", {}).get("status", "unavailable")
        if health_ok
        else "unavailable"
    )

    if chosen_page == "Social Feed":
        _render_social_feed(ollama_status)
    elif chosen_page == "Agent Directory":
        _render_agent_directory()
    elif chosen_page == "Routing Explorer":
        _render_routing_explorer()
    elif chosen_page == "Notifications":
        _render_notifications()
    elif chosen_page == "Evaluation and Settings":
        _render_evaluation_and_settings()


if __name__ == "__main__":
    main()
