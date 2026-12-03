"""Dark research UI theme helpers and metadata card components."""

from __future__ import annotations

import html
import streamlit as st


def inject_dark_research_css() -> None:
    """Inject refined dark cybersecurity/research CSS styles into Streamlit."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        .re-hero {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #0c4a6e 100%);
            border: 1px solid #1e3a5f;
            border-radius: 14px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.25rem;
        }
        .re-hero h1 {
            margin: 0;
            font-size: 1.85rem;
            color: #f8fafc;
            letter-spacing: -0.02em;
        }
        .re-hero p {
            margin: 0.45rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.96rem;
        }
        .re-card {
            background-color: #111827;
            border: 1px solid #1f2937;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
        }
        .re-card-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 0.25rem;
        }
        .re-card-value {
            font-size: 1.22rem;
            font-weight: 600;
            color: #f1f5f9;
            word-break: break-word;
        }
        .re-card-sub {
            font-size: 0.8rem;
            color: #64748b;
            margin-top: 0.2rem;
        }
        .re-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }
        .re-pill-ok { background: #064e3b; color: #6ee7b7; border: 1px solid #047857; }
        .re-pill-warn { background: #451a03; color: #fcd34d; border: 1px solid #b45309; }
        .re-pill-risk { background: #450a0a; color: #fca5a5; border: 1px solid #b91c1c; }
        .re-pill-info { background: #0c4a6e; color: #7dd3fc; border: 1px solid #0369a1; }
        code, pre {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtext: str = "") -> None:
    """Render a styled dark metadata/KPI card."""
    safe_label = html.escape(str(label))
    safe_val = html.escape(str(value))
    safe_sub = html.escape(str(subtext))
    sub_html = f'<div class="re-card-sub">{safe_sub}</div>' if safe_sub else ""
    st.markdown(
        f"""
        <div class="re-card">
            <div class="re-card-label">{safe_label}</div>
            <div class="re-card-value">{safe_val}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_pill(text: str, tone: str = "info") -> str:
    """Return an HTML status pill badge (ok, warn, risk, info)."""
    cls = {
        "ok": "re-pill-ok",
        "warn": "re-pill-warn",
        "risk": "re-pill-risk",
        "info": "re-pill-info",
    }.get(tone, "re-pill-info")
    return f'<span class="re-pill {cls}">{html.escape(text)}</span>'
