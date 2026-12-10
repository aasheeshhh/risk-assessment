"""Reusable UI building blocks: global CSS, page headers, KPI cards, callouts."""
from html import escape

import streamlit as st

from . import theme
from .config import APP_NAME, LOGO_PATH

# Minimal stroke icons (24x24, Lucide-style) so KPI cards don't depend on an icon font.
ICONS = {
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/><path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/>',
    "percent": '<line x1="19" y1="5" x2="5" y2="19"/><circle cx="6.5" cy="6.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "check": '<path d="M22 11.1V12a10 10 0 1 1-5.9-9.1"/><polyline points="22 4 12 14 9 11"/>',
    "dollar": '<line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
    "trend": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "bar": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "scale": '<line x1="12" y1="3" x2="12" y2="21"/><path d="M5 7h14"/><path d="M5 7l-3 7a3 3 0 0 0 6 0z"/><path d="M19 7l-3 7a3 3 0 0 0 6 0z"/>',
}
TONES = {"indigo": theme.INDIGO, "teal": theme.TEAL, "amber": theme.AMBER, "red": theme.RED,
         "blue": theme.BLUE, "slate": theme.SLATE}


def svg_icon(name: str, color: str, size: int = 20) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


# ----------------------------------------------------------------------------
# Global CSS: translucent colours so it works on light and dark themes
# ----------------------------------------------------------------------------
_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --cl-border: rgba(148,163,184,.32);
  --cl-card: rgba(148,163,184,.07);
  --cl-shadow: 0 1px 2px rgba(15,23,42,.05), 0 6px 18px rgba(15,23,42,.05);
  --cl-muted: .66;
  --cl-indigo: #4F46E5;
}
html, body, .stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp textarea,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6, .stApp li, .stApp td, .stApp th {
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px; }
header[data-testid="stHeader"] { background: transparent; }

/* ---- bordered containers become cards (hook: ui.card(key) -> .st-key-card-<key>) ---- */
[class*="st-key-card-"] {
  border: 1px solid var(--cl-border); border-radius: 14px; background: var(--cl-card);
  box-shadow: var(--cl-shadow); padding: 8px 12px;
}

/* ---- page header ---- */
.cl-header { margin: 0 0 1.1rem 0; }
.cl-eyebrow { font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: var(--cl-indigo); }
.cl-title { font-size: 2rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.15; margin: .15rem 0 .3rem 0; }
.cl-sub { opacity: var(--cl-muted); font-size: 1rem; max-width: 62rem; line-height: 1.5; }

/* ---- KPI cards ---- */
.cl-kpis { display: grid; grid-template-columns: repeat(var(--cols), minmax(0, 1fr)); gap: 14px; margin: .2rem 0 1.3rem 0; }
@media (max-width: 1250px) { .cl-kpis { grid-template-columns: repeat(var(--cols-md), minmax(0, 1fr)); } }
.cl-kpi { border: 1px solid var(--cl-border); background: var(--cl-card); border-radius: 14px; padding: 16px 18px;
          box-shadow: var(--cl-shadow); min-height: 124px; display: flex; flex-direction: column; justify-content: space-between; }
.cl-kpi-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.cl-kpi-label { font-size: .78rem; font-weight: 600; opacity: var(--cl-muted); letter-spacing: .02em; }
.cl-kpi-icon { width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center; flex: 0 0 34px; }
.cl-kpi-value { font-size: 1.95rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.1; margin-top: 8px; }
.cl-kpi-sub { font-size: .76rem; opacity: var(--cl-muted); margin-top: 4px; line-height: 1.35; }

/* ---- insight chips ---- */
.cl-insights { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin: 0 0 1.3rem 0; }
.cl-insight { border: 1px solid var(--cl-border); border-left-width: 4px; background: var(--cl-card); border-radius: 12px; padding: 12px 16px; }
.cl-insight b { font-weight: 700; }
.cl-insight .k { font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; opacity: var(--cl-muted); }
.cl-insight .v { font-size: .95rem; margin-top: 3px; line-height: 1.45; }

/* ---- badges / verdict ---- */
.cl-badge { display: inline-flex; align-items: center; gap: 8px; font-weight: 700; font-size: .85rem; padding: 6px 12px;
            border-radius: 999px; border: 1px solid; letter-spacing: .02em; }
.cl-verdict { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-bottom: 4px; }
.cl-verdict .t { font-size: 1.15rem; font-weight: 700; }
.cl-verdict .s { font-size: .82rem; opacity: var(--cl-muted); }
.cl-mini { display: grid; grid-template-columns: repeat(auto-fit, minmax(96px, 1fr)); gap: 10px; margin-top: 6px; }
.cl-mini > div { border: 1px solid var(--cl-border); border-radius: 12px; padding: 10px 12px; text-align: center; }
.cl-mini .v { font-weight: 800; font-size: 1.2rem; }
.cl-mini .k { font-size: .64rem; opacity: var(--cl-muted); text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }

/* ---- summary table ---- */
.cl-dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px 18px; }
.cl-dl > div { border-bottom: 1px dashed var(--cl-border); padding: 6px 0; }
.cl-dl .k { font-size: .72rem; opacity: var(--cl-muted); text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }
.cl-dl .v { font-weight: 600; }

/* ---- pipeline steps (About) ---- */
.cl-flow { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; counter-reset: step; margin: .3rem 0 1rem 0; }
.cl-step { border: 1px solid var(--cl-border); background: var(--cl-card); border-radius: 12px; padding: 12px 14px; position: relative; }
.cl-step::before { counter-increment: step; content: counter(step); display: inline-flex; width: 22px; height: 22px; border-radius: 50%;
                   background: var(--cl-indigo); color: #fff; font-size: .72rem; font-weight: 700; align-items: center; justify-content: center; margin-bottom: 6px; }
.cl-step b { display: block; font-size: .88rem; }
.cl-step span { font-size: .78rem; opacity: var(--cl-muted); line-height: 1.35; display: block; margin-top: 2px; }

/* ---- sidebar ---- */
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] { border-radius: 10px; margin: 2px 4px; padding: .5rem .7rem; font-weight: 500; }
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
  background: rgba(79,70,229,.14); font-weight: 700; box-shadow: inset 3px 0 0 var(--cl-indigo);
}
.cl-side-card { border: 1px solid var(--cl-border); background: var(--cl-card); border-radius: 12px; padding: 12px 14px; font-size: .8rem; line-height: 1.5; }
.cl-side-card .h { font-size: .68rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 700; opacity: var(--cl-muted); margin-bottom: 4px; }
.cl-side-card code { font-size: .78rem; }

/* ---- tabs & buttons polish ---- */
button[data-baseweb="tab"] { font-weight: 600; }
div[data-testid="stMetric"] { background: transparent; }

/* ---- responsive ---- */
@media (max-width: 900px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .cl-title { font-size: 1.6rem; }
}
@media (max-width: 640px) {
  .block-container { padding-top: 3.4rem; }
  .cl-mini { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .cl-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .cl-kpi { padding: 12px 14px; min-height: 108px; }
  .cl-kpi-value { font-size: 1.5rem; }
  .cl-title { font-size: 1.4rem; }
}
</style>
"""


def inject_css() -> None:
    t = theme.tokens()
    card = "rgba(255,255,255,.035)" if t.dark else "#FFFFFF"
    border = "rgba(148,163,184,.22)" if t.dark else "#E2E8F0"
    accent = theme.INDIGO_SOFT if t.dark else theme.INDIGO
    shadow = "0 1px 2px rgba(0,0,0,.35)" if t.dark else "0 1px 2px rgba(15,23,42,.05), 0 6px 18px rgba(15,23,42,.05)"
    overrides = (f"<style>:root{{--cl-card:{card};--cl-border:{border};--cl-indigo:{accent};--cl-shadow:{shadow};}}</style>")
    st.markdown(_CSS + overrides, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Components
# ----------------------------------------------------------------------------
def page_header(title: str, subtitle: str, eyebrow: str = "") -> None:
    eb = f'<div class="cl-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    st.markdown(
        f'<div class="cl-header">{eb}<div class="cl-title">{escape(title)}</div>'
        f'<div class="cl-sub">{escape(subtitle)}</div></div>',
        unsafe_allow_html=True)


def kpi_grid(items: list[dict]) -> None:
    """items: dicts with label, value, sub, icon (key of ICONS) and tone (key of TONES)."""
    cards = []
    for it in items:
        color = TONES[it.get("tone", "indigo")]
        icon = svg_icon(it.get("icon", "bar"), color)
        cards.append(
            '<div class="cl-kpi"><div class="cl-kpi-top">'
            f'<span class="cl-kpi-label">{escape(it["label"])}</span>'
            f'<span class="cl-kpi-icon" style="background:{color}22">{icon}</span></div>'
            f'<div><div class="cl-kpi-value">{escape(str(it["value"]))}</div>'
            f'<div class="cl-kpi-sub">{escape(it.get("sub", ""))}</div></div></div>')
    n = len(items)
    cols = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 3, 7: 4, 8: 4}.get(n, 4)
    st.markdown(f'<div class="cl-kpis" style="--cols:{cols};--cols-md:{min(cols, 3)}">' + "".join(cards) + "</div>",
                unsafe_allow_html=True)


def insight_row(items: list[dict]) -> None:
    """items: dicts with kicker, html (already escaped / trusted) and tone."""
    cards = [
        f'<div class="cl-insight" style="border-left-color:{TONES[it.get("tone", "indigo")]}">'
        f'<div class="k">{escape(it["kicker"])}</div><div class="v">{it["html"]}</div></div>'
        for it in items]
    st.markdown('<div class="cl-insights">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def badge(text: str, color: str) -> str:
    return (f'<span class="cl-badge" style="color:{color};background:{color}1f;border-color:{color}66">'
            f'{escape(text)}</span>')


def mini_stats(items: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div><div class="v">{escape(v)}</div><div class="k">{escape(k)}</div></div>' for k, v in items)
    return f'<div class="cl-mini">{cells}</div>'


def definition_grid(items: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div><div class="k">{escape(k)}</div><div class="v">{escape(v)}</div></div>' for k, v in items)
    return f'<div class="cl-dl">{cells}</div>'


def flow(steps: list[tuple[str, str]]) -> None:
    cells = "".join(f'<div class="cl-step"><b>{escape(t)}</b><span>{escape(d)}</span></div>' for t, d in steps)
    st.markdown(f'<div class="cl-flow">{cells}</div>', unsafe_allow_html=True)


def card(key: str):
    """A bordered container styled as a card (the key makes the CSS hook `.st-key-card-<key>`)."""
    return st.container(border=True, key=f"card-{key}")


def chart(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False, "responsive": True})


def chart_card(fig, key: str) -> None:
    with card(key):
        chart(fig, key=f"plot-{key}")


def sidebar_brand_and_footer(bundle: dict | None) -> None:
    """Logo above the navigation and a model fact card below it."""
    if LOGO_PATH.exists():
        st.logo(str(LOGO_PATH), size="large")
    with st.sidebar:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        if bundle is not None:
            strategy = bundle.get("threshold_strategy", "cost")
            st.markdown(
                f'<div class="cl-side-card"><div class="h">Production model</div>'
                f'Calibrated XGBoost<br>Decision threshold <code>{float(bundle["threshold"]):.1%}</code><br>'
                f'{escape(str(strategy)).title()}-optimal · missed default = '
                f'<b>{bundle.get("cost_fn", 5)}×</b> cost</div>',
                unsafe_allow_html=True)
        st.caption("Educational portfolio project. Not a real lending decision system.")
