"""Reusable industrial UI styling, KPI cards, and compliance banners."""

from __future__ import annotations

import streamlit as st

NAVY = "#0F2942"
SLATE = "#475569"
BORDER = "#E2E8F0"
HEALTHY_GREEN = "#15803D"
WATCH_AMBER = "#B45309"
CRITICAL_RED = "#B91C1C"

CATEGORY_COLORS = {
    "Healthy": HEALTHY_GREEN,
    "Watch": WATCH_AMBER,
    "Critical": CRITICAL_RED,
}


def inject_custom_css() -> None:
    """Apply restrained navy/slate/white industrial styling and responsive rules."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.0rem;
            max-width: 1320px;
        }
        [data-testid="stSidebar"] {
            background-color: #0F2942;
        }
        [data-testid="stSidebar"] * {
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] code {
            background-color: rgba(255, 255, 255, 0.14) !important;
            color: #FFFFFF !important;
            padding: 0.12rem 0.35rem;
            border-radius: 4px;
        }
        [data-testid="stSidebar"] .stRadio label,
        [data-testid="stSidebar"] .stCaption {
            color: #E2E8F0 !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] label {
            padding: 0.35rem 0.5rem;
            border-radius: 6px;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: rgba(255, 255, 255, 0.08);
        }
        .es-header {
            border-bottom: 2px solid #E2E8F0;
            padding-bottom: 0.65rem;
            margin-bottom: 1.0rem;
        }
        .es-title {
            color: #0F2942;
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.01em;
        }
        .es-subtitle {
            color: #475569;
            font-size: 0.92rem;
            margin-top: 0.2rem;
            margin-bottom: 0;
        }
        .es-kpi {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #0F2942;
            border-radius: 8px;
            padding: 0.8rem 0.95rem;
            margin-bottom: 0.6rem;
        }
        .es-kpi-label {
            color: #475569;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.25rem;
        }
        .es-kpi-value {
            color: #0F2942;
            font-size: 1.45rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .es-kpi-help {
            color: #64748B;
            font-size: 0.76rem;
            margin-top: 0.2rem;
        }
        .es-banner {
            background-color: #F1F5F9;
            border-left: 4px solid #0F2942;
            padding: 0.65rem 0.9rem;
            border-radius: 4px;
            font-size: 0.86rem;
            color: #1E293B;
            margin-bottom: 1rem;
        }
        .es-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            color: #FFFFFF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a clean, consistent page header."""
    st.markdown(
        f"""
        <div class="es-header">
            <h1 class="es-title">{title}</h1>
            <p class="es-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    help_text: str = "",
    accent_color: str = NAVY,
) -> None:
    """Render a compact, high-contrast industrial KPI card."""
    help_html = f'<div class="es-kpi-help">{help_text}</div>' if help_text else ""
    st.markdown(
        f"""
        <div class="es-kpi" style="border-top-color: {accent_color};">
            <div class="es-kpi-label">{label}</div>
            <div class="es-kpi-value">{value}</div>
            {help_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner(text: str) -> None:
    """Render a clear academic/simulation scope notice."""
    st.markdown(f'<div class="es-banner">{text}</div>', unsafe_allow_html=True)


def render_category_badge(category: str) -> str:
    """Return HTML pill badge for a demonstration prediction category."""
    color = CATEGORY_COLORS.get(category, SLATE)
    return f'<span class="es-badge" style="background-color: {color};">{category}</span>'
