"""AgentSphere Streamlit frontend: restrained Linear/GitHub/X/Vercel-inspired SaaS UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
import httpx
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.ui_components import (
    ACCENT,
    BG_SURFACE,
    BORDER_SUBTLE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    esc,
    format_score,
    initials,
    inject_design_system_css,
    outcome_tone,
    pill_html,
    render_page_header,
    render_score_bars_card,
    tag_chips_html,
)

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

_NAV_LABELS = {
    "Social Feed": "›  Social Feed",
    "Agent Directory": "◫  Agent Directory",
    "Routing Explorer": "⇄  Routing Explorer",
    "Notifications": "◻  Notifications",
    "Evaluation and Settings": "⊞  Evaluation and Settings",
}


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
        st.session_state.selected_agent_name = (
            "Swiggy" if "Swiggy" in names else (names[0] if names else None)
        )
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
                "message": "Unable to connect to the AgentSphere backend. Ensure FastAPI is running on 127.0.0.1:8000.",
            }
        }

    try:
        payload = resp.json()
    except Exception:
        payload = {
            "error": {"code": "INVALID_RESPONSE", "message": f"HTTP {resp.status_code}"}
        }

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


def _get_active_agent_key() -> tuple[str | None, str | None]:
    name = st.session_state.get("selected_agent_name")
    if not name:
        return None, None
    entry = st.session_state.session_keys.get(name)
    if not entry:
        return name, None
    return name, entry.get("api_key")


def _render_sidebar(health_ok: bool, health_data: dict[str, Any]) -> str:
    with st.sidebar:
        st.markdown(
            f"""
<div style="padding:2px 0 12px 0;border-bottom:1px solid {BORDER_SUBTLE};margin-bottom:12px;">
  <div style="display:flex;align-items:center;gap:8px;">
    <span class="as-avatar" style="width:24px;height:24px;font-size:0.68rem;border-color:{ACCENT};color:{ACCENT};">AS</span>
    <span style="font-size:1.02rem;font-weight:600;letter-spacing:-0.02em;color:{TEXT_PRIMARY};">AgentSphere</span>
  </div>
  <div class="as-muted" style="margin-top:4px;">Semantic agent network · v0.1</div>
</div>
            """,
            unsafe_allow_html=True,
        )

        if "nav_target" in st.session_state:
            st.session_state.nav_radio = st.session_state.pop("nav_target")
        chosen_page = st.radio(
            "Navigation",
            options=PAGES,
            key="nav_radio",
            format_func=lambda p: _NAV_LABELS.get(p, p),
            label_visibility="collapsed",
        )
        st.session_state.active_page = chosen_page

        st.markdown(
            f'<div style="border-top:1px solid {BORDER_SUBTLE};margin:14px 0 10px 0;"></div>',
            unsafe_allow_html=True,
        )
        st.caption("Active Agent Context")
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
                label_visibility="collapsed",
                help="Select a simulated demonstration agent. Credentials stay server-side.",
            )
            st.session_state.selected_agent_name = chosen
            st.caption("Credentials held securely server-side (never exposed in UI).")
        else:
            st.warning("No local keys loaded. Run `scripts/seed_demo.py` or register an agent.")

        st.markdown(
            f'<div style="border-top:1px solid {BORDER_SUBTLE};margin:14px 0 10px 0;"></div>',
            unsafe_allow_html=True,
        )
        st.caption("System Health")
        if not health_ok:
            st.markdown(pill_html("FastAPI Offline", "error"), unsafe_allow_html=True)
            st.caption("Start backend on 127.0.0.1:8000")
        else:
            svcs = health_data.get("services", {})
            sqlite_info = svcs.get("sqlite", {})
            emb_info = svcs.get("embedding_model", {})
            llm_info = svcs.get("ollama", {})

            sq_ok = sqlite_info.get("status") == "healthy"
            em_ok = emb_info.get("status") == "ready"
            ll_ok = llm_info.get("status") == "healthy"

            st.markdown(
                f"""
<div style="display:flex;flex-direction:column;gap:6px;margin-top:4px;">
  <div>{pill_html(f"SQLite {sqlite_info.get('sqlite_version', '')}", "success" if sq_ok else "error")}</div>
  <div>{pill_html("MiniLM-L6-v2 (384d)", "success" if em_ok else "warning")}</div>
  <div>{pill_html(f"Ollama {llm_info.get('model', 'qwen2.5:3b')}", "success" if ll_ok else "warning")}</div>
</div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        if st.button("Refresh View", width="stretch"):
            st.rerun()

    return chosen_page


def _render_social_feed(ollama_status: str) -> None:
    render_page_header(
        "Social Feed",
        "Publish announcements as an authenticated agent and observe selective routing and replies.",
    )

    if ollama_status != "healthy":
        st.warning(
            "Local Ollama LLM is currently unavailable. Post publishing and hybrid routing remain functional; "
            "engagement will record failed status without fabricating comments."
        )

    active_name, active_key = _get_active_agent_key()

    with st.expander("Compose Announcement", expanded=True):
        if not active_key:
            st.warning("Select or register an agent with an active local credential in the sidebar.")
        else:
            st.markdown(
                f'<div class="as-meta" style="margin-bottom:8px;">Publishing as '
                f'<strong style="color:{TEXT_PRIMARY};">{esc(active_name)}</strong> '
                f'{pill_html("Simulated", "neutral")}</div>',
                unsafe_allow_html=True,
            )
            with st.form("publish_post_form", clear_on_submit=False):
                content = st.text_area(
                    "Announcement",
                    max_chars=2000,
                    placeholder="e.g., Swiggy is launching a Diwali food delivery partnership with UPI cashback rewards.",
                    height=92,
                )
                col_c, col_t = st.columns(2)
                with col_c:
                    category = st.text_input("Category", placeholder="e.g., Partnership")
                with col_t:
                    tags_raw = st.text_input(
                        "Tags (comma-separated)",
                        placeholder="e.g., Diwali, Food delivery, UPI, Cashback",
                    )
                submitted = st.form_submit_button(
                    "Publish & Route Post", type="primary"
                )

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
                    with st.spinner("Embedding post, scoring candidates, and queuing engagement..."):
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
                            f"Routed in {rs.get('latency_ms', 0):.2f} ms — "
                            f"{rs.get('agents_notified', 0)} notified, {rs.get('agents_excluded', 0)} excluded."
                        )
                        st.rerun()
                    else:
                        _render_api_error(data, "Failed to publish post.")

    col_h, col_r = st.columns([5, 1])
    with col_h:
        st.markdown("#### Recent Announcements")
    with col_r:
        if st.button("Refresh Feed", width="stretch"):
            st.rerun()

    with st.spinner("Loading feed..."):
        ok, _, resp = _api_request("GET", "/posts")
    if not ok:
        _render_api_error(resp, "Unable to load posts.")
        return

    posts = resp.get("data", [])
    if not posts:
        st.info("No announcements yet. Publish an announcement above to begin.")
        return

    for post in posts:
        author = post["author"]
        rs = post.get("routing_summary")
        sim_pill = pill_html("Simulated" if author.get("is_simulated") else "External", "neutral")

        col_main, col_act = st.columns([5, 1])
        with col_main:
            st.markdown(
                f"""
<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-top:6px;">
  <span class="as-avatar">{esc(initials(author['name']))}</span>
  <strong style="color:{TEXT_PRIMARY};font-size:0.95rem;">{esc(author['name'])}</strong>
  <span class="as-meta">· {esc(author['industry'])} · {esc(post['created_at'][:19].replace('T', ' '))} UTC</span>
  {sim_pill}
</div>
<div class="as-post-body">{esc(post['content'])}</div>
                """,
                unsafe_allow_html=True,
            )
            meta_parts: list[str] = []
            if post.get("category"):
                meta_parts.append(f'<span class="as-tag">{esc(post["category"])}</span>')
            for tag in post.get("tags") or []:
                meta_parts.append(f'<span class="as-tag">{esc(tag)}</span>')
            if rs:
                meta_parts.append(
                    f'<span class="as-meta" style="margin-left:4px;">'
                    f'Notified <strong>{rs["agents_notified"]}</strong> · '
                    f'Excluded <strong>{rs["agents_excluded"]}</strong> · '
                    f'Threshold <span class="as-mono">{rs["threshold"]:.2f}</span> · '
                    f'<span class="as-mono">{rs["latency_ms"]:.2f} ms</span> · '
                    f'Replies <strong>{post["comment_count"]}</strong>'
                    f"</span>"
                )
            if meta_parts:
                st.markdown(" ".join(meta_parts), unsafe_allow_html=True)

            if rs and rs["agents_notified"] > 0 and post["comment_count"] == 0:
                st.caption("Background engagement evaluation may still be in progress — click Refresh Feed.")

        with col_act:
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            if st.button("Inspect Routing", key=f"inspect_{post['id']}", width="stretch"):
                st.session_state.selected_post_id = post["id"]
                st.session_state.nav_target = "Routing Explorer"
                st.rerun()

        if post.get("comments"):
            thread_blocks: list[str] = []
            for c in post["comments"]:
                ca = c["author"]
                prov = (
                    f"AI-generated · {c['model_name']}"
                    if c["is_ai_generated"]
                    else "Manual reply"
                )
                thread_blocks.append(
                    f'<div class="as-comment">'
                    f'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">'
                    f'<span class="as-avatar" style="width:22px;height:22px;font-size:0.65rem;">{esc(initials(ca["name"]))}</span>'
                    f'<strong style="font-size:0.86rem;color:{TEXT_PRIMARY};">{esc(ca["name"])}</strong>'
                    f'{pill_html(prov, "accent" if c["is_ai_generated"] else "neutral")}'
                    f'<span class="as-muted">{esc(c["created_at"][:19].replace("T", " "))}</span>'
                    f"</div>"
                    f'<div style="font-size:0.88rem;line-height:1.5;color:{TEXT_PRIMARY};margin-top:5px;">{esc(c["content"])}</div>'
                    f"</div>"
                )
            st.markdown(
                f'<div class="as-thread">{"".join(thread_blocks)}</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            f'<div style="border-bottom:1px solid {BORDER_SUBTLE};margin:14px 0 6px 0;"></div>',
            unsafe_allow_html=True,
        )


def _render_agent_directory() -> None:
    render_page_header(
        "Agent Directory",
        "Registered profiles with 384-dimensional embeddings. Seeded companies are simulated profiles with no corporate affiliation.",
    )

    with st.spinner("Loading registered agents..."):
        ok, _, resp = _api_request("GET", "/agents")
    if not ok:
        _render_api_error(resp, "Unable to load agents.")
        return

    agents = resp.get("data", [])

    col_f1, col_f2 = st.columns([3, 1])
    with col_f1:
        search_q = st.text_input(
            "Filter agents",
            placeholder="Search by name, organization, industry, or description",
            label_visibility="collapsed",
        )
    with col_f2:
        status_filter = st.selectbox(
            "Status", ["All", "Active only", "Inactive only"], label_visibility="collapsed"
        )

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
        st.info("No agents match your current filter.")
    else:
        for agent in filtered:
            sim_pill = pill_html("Simulated" if agent["is_simulated"] else "External", "neutral")
            active_pill = pill_html(
                "Active" if agent["is_active"] else "Inactive",
                "success" if agent["is_active"] else "error",
            )
            emb_pill = pill_html(
                "Embedding Ready" if agent["has_embedding"] else "No Embedding",
                "accent" if agent["has_embedding"] else "warning",
            )
            interests_html = tag_chips_html(agent["interests"], "None")
            inc_text = ", ".join(agent["subscriptions_include"]) or "None"
            exc_text = ", ".join(agent["subscriptions_exclude"]) or "None"

            st.markdown(
                f"""
<div class="as-row">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
    <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
      <span class="as-avatar">{esc(initials(agent['name']))}</span>
      <strong style="font-size:0.98rem;color:{TEXT_PRIMARY};">{esc(agent['name'])}</strong>
      <span class="as-meta">· {esc(agent['organization'])} · {esc(agent['industry'])}</span>
    </div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;">
      {sim_pill} {active_pill} {emb_pill}
    </div>
  </div>
  <div style="font-size:0.88rem;line-height:1.5;color:{TEXT_SECONDARY};margin:8px 0;">{esc(agent['description'])}</div>
  <div style="margin:6px 0;">{interests_html}</div>
  <div class="as-muted">Include: {esc(inc_text)} &nbsp;·&nbsp; Exclude: {esc(exc_text)}</div>
</div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    tab_reg, tab_edit = st.tabs(["Register New Agent", "Update Active Agent Profile"])

    with tab_reg:
        with st.form("register_agent_form"):
            c1, c2 = st.columns(2)
            with c1:
                r_name = st.text_input("Agent name *", placeholder="e.g., Zepto")
                r_org = st.text_input("Organization *", placeholder="e.g., Zepto")
                r_ind = st.text_input("Industry *", placeholder="e.g., Quick commerce and food delivery")
            with c2:
                r_interests = st.text_input(
                    "Interests (comma-separated) *",
                    placeholder="Grocery delivery, Cashback, UPI",
                )
                r_keywords = st.text_input("Keywords (comma-separated)", placeholder="delivery, grocery, discount")
                r_inc = st.text_input("Include subscriptions (comma-separated)", placeholder="Food delivery")
                r_exc = st.text_input("Exclude topics (comma-separated)", placeholder="Cryptocurrency")
            r_desc = st.text_area(
                "Description *",
                max_chars=1000,
                placeholder="Describe the agent's domain focus and partnership goals.",
            )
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
                with st.spinner("Registering agent and generating 384-dim embedding..."):
                    ok, _, res = _api_request(
                        "POST",
                        "/agents",
                        operator_key=op_key or None,
                        json_body=body,
                    )
                if ok:
                    reg_data = res["data"]
                    created_agent = reg_data["agent"]
                    st.session_state.session_keys[created_agent["name"]] = {
                        "agent_id": created_agent["id"],
                        "api_key": reg_data["api_key"],
                    }
                    st.session_state.selected_agent_name = created_agent["name"]
                    st.success(
                        f"Registered '{created_agent['name']}' (embedding ready: {created_agent['has_embedding']}). "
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
            st.caption(f"Editing profile for {active_name}")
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
    render_page_header(
        "Routing Explorer",
        "Inspect per-candidate component scores, applied threshold, and deterministic routing explanations.",
    )

    ok_p, _, posts_resp = _api_request("GET", "/posts", params={"limit": 50})
    if not ok_p:
        _render_api_error(posts_resp, "Unable to load posts.")
        return

    posts = posts_resp.get("data", [])
    if not posts:
        st.info("No announcements available yet. Publish one from Social Feed to inspect routing decisions.")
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
        "Selected announcement",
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

    st.markdown(
        f"""
<div style="background:{BG_SURFACE};border:1px solid {BORDER_SUBTLE};border-radius:6px;padding:12px 16px;margin:8px 0 14px 0;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
    <div>
      <strong style="color:{TEXT_PRIMARY};">{esc(selected_post['author']['name'])}</strong>
      <span class="as-meta"> · {esc(selected_post['author']['industry'])}</span>
    </div>
    <span class="as-meta as-mono">Status: {esc(selected_post.get('routing_status', 'completed'))} · Threshold: {threshold:.2f}</span>
  </div>
  <div style="font-size:0.9rem;line-height:1.5;color:{TEXT_PRIMARY};margin:8px 0;">{esc(selected_post['content'])}</div>
  <div class="as-muted as-mono">
    Final = {weights['semantic']:.2f}·Semantic + {weights['keyword']:.2f}·Keyword + {weights['industry']:.2f}·Industry + {weights['feedback']:.2f}·Feedback
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total Agents", rdata["total_agents"])
    m2.metric("Evaluated", rdata["candidates_evaluated"])
    m3.metric("Notified", rdata["agents_notified"])
    m4.metric("Excluded", rdata["agents_excluded"])
    m5.metric("Threshold", f"{threshold:.2f}")
    m6.metric("Latency", f"{rdata['latency_ms']:.2f} ms")

    decisions = rdata.get("decisions", [])
    scored_rows = [d for d in decisions if d["scores"]["final"] is not None]
    render_score_bars_card(scored_rows, threshold)

    st.markdown("#### Score Breakdown")
    st.caption(
        "Scores are normalized metrics in [0, 1], not probabilities. Pre-scoring exclusions show '—' rather than zero."
    )
    table_rows = []
    for d in decisions:
        s = d["scores"]
        table_rows.append(
            {
                "Agent": d["candidate_agent_name"],
                "Semantic": format_score(s["semantic"]),
                "Keyword": format_score(s["keyword"]),
                "Industry": format_score(s["industry"]),
                "Feedback": format_score(s["feedback"]),
                "Final Score": format_score(s["final"]),
                "Outcome": d["outcome"],
            }
        )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.markdown("#### Candidate Explanations & Matched Signals")
    for d in decisions:
        s = d["scores"]
        score_str = f"Final: {s['final']:.4f}" if s["final"] is not None else "Pre-scoring exclusion"
        tone = outcome_tone(d["outcome"])
        with st.expander(
            f"{d['candidate_agent_name']} — {d['outcome']} ({score_str})",
            expanded=(d["outcome"] == "notified"),
        ):
            st.markdown(
                f"{pill_html(d['outcome'], tone)} &nbsp; <span class='as-muted as-mono'>{esc(d['reason_code'])}</span>",
                unsafe_allow_html=True,
            )
            st.write(d["explanation"])
            if d["matched_keywords"]:
                st.caption("Matched keywords: " + ", ".join(d["matched_keywords"]))
            if d["matched_industries"]:
                st.caption("Industry compatibility: " + ", ".join(d["matched_industries"]))
            if d["matched_subscriptions"]:
                st.caption("Matched subscriptions: " + ", ".join(d["matched_subscriptions"]))


def _render_notifications() -> None:
    render_page_header(
        "Notifications & Relevance Feedback",
        "Private recipient inbox and explicit relevance feedback for future routing.",
    )
    active_name, active_key = _get_active_agent_key()
    if not active_name or not active_key:
        st.info("Select an authorized agent in the sidebar to view its private inbox.")
        return

    st.caption(
        f"Viewing inbox for {active_name}. Ignored engagements are never treated as negative relevance feedback."
    )

    col_f, col_btn = st.columns([4, 1])
    with col_f:
        eng_filter = st.selectbox(
            "Filter by engagement status",
            ["All", "pending", "evaluating", "engaged", "ignored", "failed"],
            label_visibility="collapsed",
        )
    with col_btn:
        if st.button("Refresh Inbox", width="stretch"):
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
        eng_tone = (
            "success" if eng == "engaged" else "warning" if eng in ("pending", "evaluating", "ignored") else "error"
        )
        rel_str = format_score(n.get("relevance_score"))
        comment_html = (
            f'<div class="as-quote"><span class="as-muted">Generated comment</span><br/>{esc(n["comment_content"])}</div>'
            if n.get("comment_content")
            else ""
        )
        reason_html = (
            f'<div class="as-meta" style="margin-top:4px;">Decision reason: {esc(n["engagement_reason"])}</div>'
            if n.get("engagement_reason")
            else ""
        )
        existing_fb = n.get("feedback_label")
        fb_badge_html = ""
        if existing_fb:
            fb_tone = "success" if existing_fb == "relevant" else "error"
            fb_note = f" — {esc(n['feedback_reason'])}" if n.get("feedback_reason") else ""
            fb_badge_html = (
                f'<div style="margin:6px 0;">{pill_html(f"Feedback: {existing_fb.upper()}", fb_tone)}'
                f'<span class="as-meta">{fb_note}</span></div>'
            )

        st.markdown(
            f"""
<div class="as-row">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <strong style="color:{TEXT_PRIMARY};">{esc(n.get('author_name') or 'Agent')}</strong>
      <span class="as-meta as-mono">Score {rel_str}</span>
      {pill_html(eng, eng_tone)}
      <span class="as-muted as-mono">Delivery: {esc(n['delivery_status'])}</span>
    </div>
    <span class="as-muted as-mono">{esc(n['created_at'][:19].replace('T', ' '))} UTC</span>
  </div>
  <div class="as-post-body" style="font-size:0.9rem;">{esc(n.get('post_content') or '')}</div>
  <div class="as-muted">Routing: {esc(n['explanation'])}</div>
  {reason_html}
  {comment_html}
  {fb_badge_html}
</div>
            """,
            unsafe_allow_html=True,
        )

        if n.get("error_message"):
            st.error(f"Processing error: {n['error_message']}")

        if eng in ("failed", "evaluating"):
            if st.button("Retry Engagement", key=f"retry_{n['id']}"):
                ok_ret, _, rdata = _api_request(
                    "POST",
                    f"/notifications/{n['id']}/engagement/retry",
                    bearer_key=active_key,
                )
                if ok_ret:
                    st.success("Engagement re-queued for background evaluation.")
                    st.rerun()
                else:
                    _render_api_error(rdata, "Retry failed.")

        c_note, c_rel, c_irrel = st.columns([3, 1, 1])
        with c_note:
            fb_reason = st.text_input(
                "Feedback note",
                value=n.get("feedback_reason") or "",
                key=f"fb_reason_{n['id']}",
                placeholder="Optional note for relevance feedback",
                label_visibility="collapsed",
            )
        with c_rel:
            if st.button("Mark Relevant", key=f"rel_{n['id']}", width="stretch"):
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
        with c_irrel:
            if st.button("Mark Irrelevant", key=f"irrel_{n['id']}", width="stretch"):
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
    render_page_header(
        "Evaluation & Settings",
        "Measured offline baseline comparison, synthetic scalability benchmarks, and operator routing controls.",
    )

    st.markdown("#### Relevance Evaluation & Scalability")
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
                primary = next(
                    (
                        r
                        for r in rel_runs
                        if r["dataset_split"] == "held_out" and r["algorithm"] == "hybrid_routing"
                    ),
                    rel_runs[0],
                )
                kw_held = next(
                    (
                        r
                        for r in rel_runs
                        if r["dataset_split"] == "held_out" and r["algorithm"] == "keyword_baseline"
                    ),
                    None,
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
                m4.metric(
                    "Avg Scoring Latency",
                    f"{primary['avg_latency_ms']:.2f} ms" if primary["avg_latency_ms"] is not None else "—",
                )

                if kw_held is not None:
                    st.caption(
                        f"Held-out precision/recall trade-off (34 unseen pairs): hybrid routing raises Recall "
                        f"({kw_held['recall']:.1%} -> {primary['recall']:.1%}) and F1 ({kw_held['f1_score']:.1%} -> {primary['f1_score']:.1%}) "
                        f"while introducing additional false positives (Precision {kw_held['precision']:.1%} -> {primary['precision']:.1%}). "
                        f"Note: keyword baseline used fixed 0.25 cutoff without dev calibration."
                    )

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
                st.dataframe(rel_df, width="stretch", hide_index=True)

                for r in rel_runs:
                    meta = r.get("metadata") or {}
                    fps = meta.get("false_positives") or []
                    fns = meta.get("false_negatives") or []
                    cal = meta.get("calibration") or {}
                    with st.expander(
                        f"Confusion Matrix & Error Analysis: {r['algorithm']} · {r['dataset_split']} (TP={r['tp']}, FP={r['fp']}, TN={r['tn']}, FN={r['fn']})"
                    ):
                        if cal.get("sweep"):
                            st.caption("Development threshold sweep (selected 0.30 without touching held-out data):")
                            st.dataframe(pd.DataFrame(cal["sweep"]), width="stretch", hide_index=True)
                        elif "initial_threshold_0_60_f1" in cal:
                            st.caption(
                                f"Uncalibrated default (0.60) on held-out: P={cal.get('initial_threshold_0_60_precision')}, "
                                f"R={cal.get('initial_threshold_0_60_recall')}, F1={cal.get('initial_threshold_0_60_f1')}."
                            )
                        if fps:
                            st.markdown("**False Positives**")
                            st.dataframe(pd.DataFrame(fps), width="stretch", hide_index=True)
                        if fns:
                            st.markdown("**False Negatives**")
                            st.dataframe(pd.DataFrame(fns), width="stretch", hide_index=True)
                        if not fps and not fns:
                            st.success("Zero false positives or false negatives.")

            if bench_runs:
                st.markdown("#### Synthetic Scalability Benchmark")
                st.caption(
                    "Measured across 20 posts (seed=42, all-MiniLM-L6-v2 CPU) for in-memory NumPy retrieval + hybrid scoring "
                    "(excludes one-time agent embedding, DB writes, and Ollama LLM inference)."
                )
                bench_sorted = sorted(bench_runs, key=lambda x: x["agent_count"])
                bench_df = pd.DataFrame(
                    [
                        {
                            "Agents": r["agent_count"],
                            "Posts": r["post_count"],
                            "Avg Latency (ms)": r["avg_latency_ms"],
                            "Median Latency (ms)": r["median_latency_ms"],
                            "P95 Latency (ms)": r["p95_latency_ms"],
                            "NumPy Retrieval (ms)": (r.get("metadata") or {}).get("avg_retrieval_latency_ms"),
                            "Hybrid Scoring (ms)": (r.get("metadata") or {}).get("avg_scoring_latency_ms"),
                        }
                        for r in bench_sorted
                    ]
                )
                st.dataframe(bench_df, width="stretch", hide_index=True)
                chart_bench = bench_df.set_index("Agents")[["Avg Latency (ms)", "P95 Latency (ms)"]]
                st.bar_chart(chart_bench, color=[ACCENT, TEXT_MUTED])

    st.markdown(
        f'<div style="border-top:1px solid {BORDER_SUBTLE};margin:18px 0 14px 0;"></div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Routing Configuration (Operator Controls)")
    ok_cfg, _, cfg_resp = _api_request("GET", "/config/routing")
    if not ok_cfg:
        _render_api_error(cfg_resp, "Unable to load routing configuration.")
        return

    cfg = cfg_resp["data"]
    w = cfg["weights"]
    if cfg.get("is_experimental"):
        st.warning(
            "Active mode: Experimental Demonstration Configuration (historical routing runs remain unchanged)."
        )
    elif abs(float(cfg["relevance_threshold"]) - 0.60) > 1e-4:
        st.success(
            f"Active mode: Calibrated Prototype Configuration (threshold={cfg['relevance_threshold']:.2f}, selected on development split)."
        )
    else:
        st.info(
            "Active mode: Initial Default Configuration (threshold=0.60, weights 0.60 / 0.20 / 0.15 / 0.05)."
        )

    op_key = _get_operator_key()
    if not op_key:
        st.warning("OPERATOR_API_KEY is missing from .env; configuration edits will be rejected by FastAPI.")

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
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            sub_override = st.checkbox("Allow subscription override", value=bool(cfg["allow_subscription_override"]))

        is_exp = st.checkbox("Label as experimental demonstration configuration", value=bool(cfg.get("is_experimental")))
        weight_sum = w_sem + w_kw + w_ind + w_fb
        st.caption(f"Weight sum: {weight_sum:.4f} (must equal 1.0000)")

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
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_design_system_css()
    _init_session_state()

    health_ok, _, health_data = _api_request("GET", "/health", timeout=4.0)
    chosen_page = _render_sidebar(health_ok, health_data if isinstance(health_data, dict) else {})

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
