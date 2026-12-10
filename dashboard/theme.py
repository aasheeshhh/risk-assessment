"""Colour tokens shared by the CSS and the Plotly charts, with light/dark awareness."""
from dataclasses import dataclass

import streamlit as st

INDIGO = "#4F46E5"
INDIGO_SOFT = "#818CF8"
BLUE = "#3B82F6"
TEAL = "#14B8A6"
AMBER = "#F59E0B"
RED = "#EF4444"
SLATE = "#94A3B8"
NAVY = "#0F172A"

COLOR_REPAID = TEAL
COLOR_DEFAULT = RED
RISK_COLORS = {"low": TEAL, "mid": AMBER, "high": RED}
FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"


@dataclass(frozen=True)
class Tokens:
    dark: bool
    text: str
    muted: str
    grid: str
    card: str
    border: str
    accent: str


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def tokens() -> Tokens:
    if is_dark():
        return Tokens(True, "#E2E8F0", "#94A3B8", "rgba(148,163,184,.16)", "#111A2E", "#243049", INDIGO_SOFT)
    return Tokens(False, "#0F172A", "#64748B", "rgba(100,116,139,.16)", "#FFFFFF", "#E2E8F0", INDIGO)
