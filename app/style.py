"""The look of the app: animations, risk gauge and risk badge.

The font and base colours are set in .streamlit/config.toml.
"""

import plotly.graph_objects as go
import streamlit as st

ACCENT = "#E50914"
ACCENT_2 = "#FF6B6B"
HIGH_RISK = 0.6

CSS = """
<style>
/* Animated dark gradient background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(-45deg, #0b0b12, #1a0a10, #0d1424, #120612);
    background-size: 400% 400%;
    animation: bgShift 18s ease infinite;
}
[data-testid="stHeader"] { background: transparent; }
@keyframes bgShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Hero */
.hero-title {
    font-size: clamp(2.2rem, 6vw, 3.2rem); font-weight: 700; line-height: 1.15;
    background: linear-gradient(90deg, #fff, ACCENT_2, ACCENT, #fff);
    background-size: 200% auto;
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: fadeUp .9s ease-out, shine 6s linear infinite;
}
.stMarkdown p.hero-sub { color: #b9b9c8; font-size: 1.15rem; animation: fadeUp 1.3s ease-out; }
@keyframes fadeUp { from {opacity:0; transform:translateY(25px);} to {opacity:1; transform:translateY(0);} }
@keyframes shine { to { background-position: 200% center; } }

/* Tabs as pills */
.stTabs [role="tablist"] { gap: 8px; border-bottom: none; box-shadow: none; }
.stTabs [role="tab"] {
    background: rgba(255,255,255,0.06); border-radius: 999px; padding: 8px 18px;
    color: #ddd; transition: all .25s ease;
}
.stTabs [role="tab"]:hover { background: rgba(229,9,20,0.25); transform: translateY(-2px); }
.stTabs [role="tab"][aria-selected="true"] { background: ACCENT; color: #fff; }
.stTabs [role="tab"][aria-selected="true"] p { color: #fff; }
.stTabs [role="tablist"]::after, .stTabs .react-aria-SelectionIndicator { display: none; }

/* Glass card for the form */
[data-testid="stForm"] {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 18px;
    box-shadow: 0 10px 40px rgba(0,0,0,0.35);
    animation: fadeUp .8s ease-out;
}

/* Buttons with glow */
.stFormSubmitButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #c40812, ACCENT); color: #fff; border: none;
    border-radius: 12px; padding: .6rem 1.6rem; font-weight: 600;
    transition: transform .2s ease, box-shadow .2s ease;
}
.stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
    color: #fff; transform: translateY(-2px) scale(1.02); box-shadow: 0 0 25px rgba(229,9,20,0.6);
}

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.05); border-radius: 16px; padding: 16px;
    border: 1px solid rgba(255,255,255,0.08); animation: fadeUp .8s ease-out;
}

/* Risk badge */
.risk-badge { display:inline-block; padding:6px 16px; border-radius:999px; font-weight:700;
    animation: pulse 2s infinite; }
.risk-high { background: rgba(229,9,20,.2); color:#ff6b6b; border:1px solid #ff6b6b; }
.risk-med  { background: rgba(255,170,0,.15); color:#ffb84d; border:1px solid #ffb84d; }
.risk-low  { background: rgba(0,200,120,.15); color:#4ade80; border:1px solid #4ade80; }
@keyframes pulse {
    0%,100% { box-shadow:0 0 0 0 rgba(255,255,255,.15); }
    50% { box-shadow:0 0 0 8px rgba(255,255,255,0); }
}

/* Respect visitors who turn animations off */
@media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
}
</style>
"""


def apply_style() -> None:
    # Replace ACCENT_2 first, because ACCENT is part of its name.
    st.html(CSS.replace("ACCENT_2", ACCENT_2).replace("ACCENT", ACCENT))


def hero(title: str, subtitle: str) -> None:
    """Large animated title. Only pass fixed text: it is inserted as HTML."""
    st.markdown(
        f'<h1 class="hero-title">{title}</h1><p class="hero-sub">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def risk_level(probability: float, threshold: float) -> str:
    """Low is below the contact threshold, so the badge always agrees with the advice."""
    if probability < threshold:
        return "Low risk"
    return "High risk" if probability >= HIGH_RISK else "Medium risk"


def risk_badge(probability: float, threshold: float) -> None:
    level = risk_level(probability, threshold)
    css_class = {"Low risk": "risk-low", "Medium risk": "risk-med", "High risk": "risk-high"}[level]
    st.markdown(f'<span class="risk-badge {css_class}">{level}</span>', unsafe_allow_html=True)


def risk_gauge(probability: float, threshold: float) -> go.Figure:
    """Dial from 0 to 100%. The white line marks the contact threshold."""
    contact, high = threshold * 100, max(HIGH_RISK, threshold) * 100
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(probability * 100),
            number={"suffix": "%", "font": {"size": 48, "color": "#fff"}},
            title={"text": "Churn risk", "font": {"color": "#ccc"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#888"},
                "bar": {"color": ACCENT},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, contact], "color": "rgba(74,222,128,0.25)"},
                    {"range": [contact, high], "color": "rgba(255,184,77,0.25)"},
                    {"range": [high, 100], "color": "rgba(229,9,20,0.30)"},
                ],
                "threshold": {
                    "line": {"color": "#fff", "width": 3},
                    "thickness": 0.9,
                    "value": contact,
                },
            },
        )
    )
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#fff",
        height=280,
        margin={"t": 60, "b": 10, "l": 30, "r": 30},
    )
    return figure
