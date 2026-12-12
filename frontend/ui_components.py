"""Reusable design-system tokens, scoped CSS, and XSS-safe presentation helpers."""

from __future__ import annotations

import html
from typing import Any, Sequence

import streamlit as st

# Design Tokens (Restrained Dark Theme: Linear / GitHub / X / Vercel inspired)
BG_MAIN = "#111214"
BG_SIDEBAR = "#161719"
BG_SURFACE = "#1A1B1E"
BORDER_SUBTLE = "#2C2E32"
TEXT_PRIMARY = "#EDEDEE"
TEXT_SECONDARY = "#92969F"
TEXT_MUTED = "#686D76"
ACCENT = "#8EAD9A"
SUCCESS = "#67A981"
WARNING = "#C6A15B"
ERROR = "#D47777"


def esc(value: Any) -> str:
    """Escape untrusted dynamic text strictly before embedding in scoped layout markup."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def initials(name: str) -> str:
    parts = [p for p in name.strip().split() if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[1][0]).upper()
    return name[:2].upper() if name else "AG"


def format_score(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "—"


def outcome_tone(outcome: str) -> str:
    if outcome == "notified":
        return "success"
    if outcome in ("below_threshold", "recipient_limit"):
        return "warning"
    if outcome in ("explicit_exclusion", "inactive_agent", "embedding_unavailable"):
        return "error"
    return "neutral"


def _tone_color(tone: str) -> str:
    return {
        "success": SUCCESS,
        "warning": WARNING,
        "error": ERROR,
        "accent": ACCENT,
        "neutral": TEXT_SECONDARY,
    }.get(tone, TEXT_SECONDARY)


def inject_design_system_css() -> None:
    """Apply restrained 4px/8px grid styling, typography, and accessible focus states."""
    st.markdown(
        f"""
<style>
  :root {{
    --as-bg: {BG_MAIN};
    --as-sidebar: {BG_SIDEBAR};
    --as-surface: {BG_SURFACE};
    --as-border: {BORDER_SUBTLE};
    --as-text: {TEXT_PRIMARY};
    --as-text-sec: {TEXT_SECONDARY};
    --as-text-muted: {TEXT_MUTED};
    --as-accent: {ACCENT};
    --as-success: {SUCCESS};
    --as-warning: {WARNING};
    --as-error: {ERROR};
  }}

  html, body, [class*="css"] {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    color: var(--as-text);
  }}

  .stApp {{
    background-color: var(--as-bg);
  }}

  /* Tighten page block padding for dense desktop/laptop workflows */
  .block-container {{
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1180px !important;
  }}

  /* Sidebar styling */
  section[data-testid="stSidebar"] {{
    background-color: var(--as-sidebar) !important;
    border-right: 1px solid var(--as-border) !important;
  }}
  section[data-testid="stSidebar"] .block-container {{
    padding-top: 1.25rem !important;
  }}

  /* Hide noisy Streamlit top decoration while keeping sidebar toggle accessible */
  #MainMenu {{ visibility: hidden; }}
  footer {{ visibility: hidden; }}

  /* Sidebar navigation radio styled like compact Linear nav links */
  section[data-testid="stSidebar"] div[role="radiogroup"] {{
    gap: 2px;
  }}
  section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    padding: 7px 10px !important;
    border-radius: 6px !important;
    border: 1px solid transparent !important;
    transition: background-color 120ms ease, border-color 120ms ease;
    margin-bottom: 2px !important;
  }}
  section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    background-color: var(--as-surface) !important;
    border-color: var(--as-border) !important;
  }}
  section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
  section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background-color: var(--as-surface) !important;
    border-color: var(--as-border) !important;
  }}

  /* Restrained surface & button styles */
  div[data-testid="stForm"], div[data-testid="stExpander"] {{
    background-color: var(--as-surface);
    border: 1px solid var(--as-border) !important;
    border-radius: 6px !important;
  }}

  .stButton > button, .stFormSubmitButton > button {{
    border-radius: 6px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    border: 1px solid var(--as-border) !important;
    padding: 0.38rem 0.85rem !important;
    min-height: 34px !important;
  }}
  .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
    background-color: var(--as-accent) !important;
    color: #111214 !important;
    border-color: var(--as-accent) !important;
    font-weight: 600 !important;
  }}
  .stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible,
  input:focus-visible, textarea:focus-visible, select:focus-visible {{
    outline: 2px solid var(--as-accent) !important;
    outline-offset: 2px !important;
  }}

  /* Compact metrics strip */
  div[data-testid="stMetric"] {{
    background-color: var(--as-surface);
    border: 1px solid var(--as-border);
    border-radius: 6px;
    padding: 10px 14px;
  }}
  div[data-testid="stMetricLabel"] {{
    font-size: 0.74rem !important;
    color: var(--as-text-sec) !important;
  }}
  div[data-testid="stMetricValue"] {{
    font-size: 1.25rem !important;
    font-weight: 600 !important;
    font-variant-numeric: tabular-nums;
  }}

  /* Reusable component classes */
  .as-page-head {{
    padding-bottom: 12px;
    margin-bottom: 16px;
    border-bottom: 1px solid var(--as-border);
  }}
  .as-page-title {{
    font-size: 1.35rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--as-text);
    margin: 0 0 4px 0;
  }}
  .as-page-sub {{
    font-size: 0.86rem;
    color: var(--as-text-sec);
    margin: 0;
  }}
  .as-row {{
    padding: 16px 0;
    border-bottom: 1px solid var(--as-border);
  }}
  .as-avatar {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    border-radius: 6px;
    background-color: var(--as-surface);
    border: 1px solid var(--as-border);
    color: var(--as-text);
    font-size: 0.72rem;
    font-weight: 600;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    margin-right: 8px;
    flex-shrink: 0;
  }}
  .as-meta {{
    font-size: 0.78rem;
    color: var(--as-text-sec);
    font-variant-numeric: tabular-nums;
  }}
  .as-muted {{
    font-size: 0.76rem;
    color: var(--as-text-muted);
  }}
  .as-tag {{
    display: inline-block;
    font-size: 0.72rem;
    color: var(--as-text-sec);
    background-color: var(--as-surface);
    border: 1px solid var(--as-border);
    border-radius: 4px;
    padding: 1px 7px;
    margin-right: 5px;
    margin-bottom: 4px;
  }}
  .as-pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.72rem;
    font-weight: 500;
    padding: 1px 8px;
    border-radius: 4px;
    border: 1px solid var(--as-border);
    background-color: var(--as-surface);
    color: var(--as-text-sec);
  }}
  .as-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    display: inline-block;
  }}
  .as-post-body {{
    font-size: 0.94rem;
    line-height: 1.55;
    color: var(--as-text);
    margin: 8px 0 10px 0;
  }}
  .as-thread {{
    margin-top: 10px;
    margin-left: 14px;
    padding-left: 14px;
    border-left: 2px solid var(--as-border);
  }}
  .as-comment {{
    padding: 8px 0;
  }}
  .as-quote {{
    background-color: var(--as-surface);
    border-left: 2px solid var(--as-accent);
    padding: 8px 12px;
    border-radius: 0 4px 4px 0;
    font-size: 0.88rem;
    line-height: 1.45;
    color: var(--as-text);
    margin: 8px 0;
  }}
  .as-bar-wrap {{
    background-color: var(--as-surface);
    border: 1px solid var(--as-border);
    border-radius: 6px;
    padding: 12px 16px;
    margin: 12px 0 16px 0;
  }}
  .as-bar-row {{
    display: grid;
    grid-template-columns: 130px 1fr 72px 110px;
    align-items: center;
    gap: 12px;
    margin: 8px 0;
    font-size: 0.82rem;
  }}
  @media (max-width: 768px) {{
    .as-bar-row {{
      grid-template-columns: 100px 1fr 58px;
    }}
    .as-bar-outcome {{
      display: none;
    }}
  }}
  .as-bar-track {{
    position: relative;
    height: 8px;
    background-color: #222428;
    border-radius: 4px;
    overflow: visible;
  }}
  .as-bar-fill {{
    height: 100%;
    border-radius: 4px;
  }}
  .as-bar-thresh {{
    position: absolute;
    top: -4px;
    bottom: -4px;
    width: 2px;
    background-color: {TEXT_PRIMARY};
    opacity: 0.85;
  }}
  .as-mono {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
<div class="as-page-head">
  <h1 class="as-page-title">{esc(title)}</h1>
  <p class="as-page-sub">{esc(subtitle)}</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def pill_html(label: str, tone: str = "neutral") -> str:
    color = _tone_color(tone)
    return (
        f'<span class="as-pill">'
        f'<span class="as-dot" style="background:{color};"></span>'
        f'{esc(label)}'
        f"</span>"
    )


def tag_chips_html(items: Sequence[str], empty_label: str = "None") -> str:
    if not items:
        return f'<span class="as-muted">{esc(empty_label)}</span>'
    return "".join(f'<span class="as-tag">{esc(item)}</span>' for item in items)


def render_score_bars_card(scored_decisions: Sequence[dict[str, Any]], threshold: float) -> None:
    """Render compact horizontal score bars with an explicit vertical threshold marker."""
    if not scored_decisions:
        return
    pct_thresh = max(0.0, min(100.0, float(threshold) * 100.0))
    rows_html: list[str] = []
    for d in scored_decisions:
        score = float(d["scores"]["final"])
        pct_val = max(0.0, min(100.0, score * 100.0))
        color = ACCENT if d["outcome"] == "notified" else TEXT_MUTED
        rows_html.append(
            f'<div class="as-bar-row">'
            f'<div style="color:{TEXT_PRIMARY};font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{esc(d["candidate_agent_name"])}</div>'
            f'<div class="as-bar-track">'
            f'<div class="as-bar-fill" style="width:{pct_val:.1f}%;background:{color};"></div>'
            f'<div class="as-bar-thresh" style="left:{pct_thresh:.1f}%;" title="Threshold {threshold:.2f}"></div>'
            f"</div>"
            f'<div class="as-mono" style="text-align:right;color:{TEXT_PRIMARY};">{score:.4f}</div>'
            f'<div class="as-bar-outcome">{pill_html(d["outcome"], outcome_tone(d["outcome"]))}</div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="as-bar-wrap">'
        f'<div class="as-meta" style="display:flex;justify-content:space-between;margin-bottom:8px;">'
        f'<span>Final Relevance Score Distribution</span>'
        f'<span class="as-mono">Threshold marker: {threshold:.2f}</span>'
        f"</div>"
        f'{"".join(rows_html)}'
        f"</div>",
        unsafe_allow_html=True,
    )
