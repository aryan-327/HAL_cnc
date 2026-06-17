"""
CNC Milling Machine Digital Twin – Streamlit Dashboard
=======================================================
Premium dark industrial control-room UI with:
  • Live KPI cards  (RPM · Temperature · Vibration · Health)
  • Live Plotly trend charts
  • AI failure-prediction (Linear Regression + Isolation Forest anomaly detection)
  • Digital Twin Health Score, OEE, Tool Wear
  • Maintenance Recommendation Panel
  • MQTT Emergency Stop button
  • PDF Report download

Run:
    # Terminal 1 – start simulator
    python simulator.py

    # Terminal 2 – start dashboard
    streamlit run app.py
"""

# ── Standard library ──────────────────────────────────────────────────────────
import json
import time
import subprocess
import sys
import os
import io
from datetime import datetime, timedelta
from pathlib import Path

# ── Third-party ───────────────────────────────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ── Project modules ───────────────────────────────────────────────────────────
from mqtt_client import publish_stop, get_broker_status

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_FILE    = Path(__file__).parent / "cnc_data.json"
HISTORY_FILE = Path(__file__).parent / "cnc_history.json"
FAILURE_TEMP = 100.0          # °C
REFRESH_MS   = 1200           # dashboard auto-refresh interval

# ── Colour palette ─────────────────────────────────────────────────────────────
CLR_BG       = "#0a0e1a"
CLR_CARD     = "#111827"
CLR_BORDER   = "#1f2937"
CLR_ACCENT   = "#00d4ff"
CLR_GREEN    = "#10b981"
CLR_YELLOW   = "#f59e0b"
CLR_RED      = "#ef4444"
CLR_TEXT     = "#e5e7eb"
CLR_MUTED    = "#6b7280"
CLR_CHART_BG = "#0d1526"
PLOT_TEMPLATE = "plotly_dark"

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG  (must be first Streamlit call)
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CNC Digital Twin",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ═══════════════════════════════════════════════════════════════════════════════
#  GLOBAL CSS  – glassmorphism dark industrial theme
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<style>
  /* ── Google Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Share+Tech+Mono&family=Exo+2:wght@300;400;600;800&display=swap');

  /* ── Reset & root ── */
  html, body, [data-testid="stAppViewContainer"] {{
      background: {CLR_BG} !important;
      color: {CLR_TEXT} !important;
      font-family: 'Exo 2', sans-serif;
  }}
  [data-testid="stAppViewContainer"] {{
      background: radial-gradient(ellipse at 20% 10%, #0f1e38 0%, {CLR_BG} 60%) !important;
  }}
  [data-testid="stHeader"] {{ background: transparent !important; }}
  section[data-testid="stSidebar"] {{ background: #080c16 !important; }}

  /* ── Hide Streamlit chrome ── */
  #MainMenu, footer, [data-testid="stToolbar"] {{ visibility: hidden; }}

  /* ── KPI card ── */
  .kpi-card {{
      background: rgba(17,24,39,0.85);
      backdrop-filter: blur(12px);
      border: 1px solid {CLR_BORDER};
      border-radius: 14px;
      padding: 20px 24px;
      position: relative;
      overflow: hidden;
      box-shadow: 0 4px 30px rgba(0,0,0,0.4);
      transition: transform .2s;
  }}
  .kpi-card::before {{
      content: '';
      position: absolute;
      top: 0; left: 0; right: 0;
      height: 2px;
      background: linear-gradient(90deg, transparent, {CLR_ACCENT}, transparent);
  }}
  .kpi-card:hover {{ transform: translateY(-2px); }}
  .kpi-label {{
      font-family: 'Rajdhani', sans-serif;
      font-size: 11px;
      letter-spacing: 2.5px;
      text-transform: uppercase;
      color: {CLR_MUTED};
      margin-bottom: 8px;
  }}
  .kpi-value {{
      font-family: 'Share Tech Mono', monospace;
      font-size: 38px;
      font-weight: 700;
      line-height: 1;
      margin-bottom: 6px;
  }}
  .kpi-unit {{
      font-size: 13px;
      color: {CLR_MUTED};
      margin-left: 4px;
  }}
  .kpi-badge {{
      display: inline-block;
      font-family: 'Rajdhani', sans-serif;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 1.5px;
      padding: 3px 10px;
      border-radius: 20px;
      text-transform: uppercase;
  }}
  .badge-green  {{ background: rgba(16,185,129,.15); color: {CLR_GREEN};  border: 1px solid rgba(16,185,129,.3);  }}
  .badge-yellow {{ background: rgba(245,158,11,.15); color: {CLR_YELLOW}; border: 1px solid rgba(245,158,11,.3);  }}
  .badge-red    {{ background: rgba(239,68,68,.15);  color: {CLR_RED};    border: 1px solid rgba(239,68,68,.3);   }}
  .badge-grey   {{ background: rgba(107,114,128,.15);color: {CLR_MUTED};  border: 1px solid rgba(107,114,128,.3); }}

  /* ── Section heading ── */
  .section-title {{
      font-family: 'Rajdhani', sans-serif;
      font-size: 13px;
      letter-spacing: 3px;
      text-transform: uppercase;
      color: {CLR_ACCENT};
      margin: 28px 0 14px;
      display: flex;
      align-items: center;
      gap: 10px;
  }}
  .section-title::after {{
      content: '';
      flex: 1;
      height: 1px;
      background: linear-gradient(90deg, {CLR_BORDER}, transparent);
  }}

  /* ── Panel (glass) ── */
  .panel {{
      background: rgba(13,21,38,0.7);
      backdrop-filter: blur(8px);
      border: 1px solid {CLR_BORDER};
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 16px;
  }}

  /* ── Prediction row ── */
  .pred-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 0;
      border-bottom: 1px solid {CLR_BORDER};
  }}
  .pred-row:last-child {{ border-bottom: none; }}
  .pred-label {{ font-family:'Rajdhani',sans-serif; font-size:13px; color:{CLR_MUTED}; letter-spacing:1px; }}
  .pred-val   {{ font-family:'Share Tech Mono',monospace; font-size:20px; font-weight:700; }}

  /* ── Progress bar ── */
  .bar-wrap  {{ background:{CLR_BORDER}; border-radius:4px; height:8px; margin-top:4px; }}
  .bar-fill  {{ height:8px; border-radius:4px; transition: width .6s; }}

  /* ── Maintenance card ── */
  .maint-item {{
      display: flex;
      align-items: flex-start;
      gap: 12px;
      padding: 12px 0;
      border-bottom: 1px solid {CLR_BORDER};
  }}
  .maint-item:last-child {{ border-bottom: none; }}
  .maint-icon {{ font-size:20px; margin-top:2px; flex-shrink:0; }}
  .maint-text {{ font-size:13px; line-height:1.5; color:{CLR_TEXT}; }}
  .maint-priority {{
      font-family:'Rajdhani',sans-serif;
      font-size:10px;
      letter-spacing:1.5px;
      font-weight:700;
      padding:2px 8px;
      border-radius:10px;
      margin-left:auto;
      white-space:nowrap;
      flex-shrink:0;
  }}

  /* ── Emergency stop button ── */
  div[data-testid="stButton"] button[kind="secondary"] {{
      background: linear-gradient(135deg, #7f1d1d, #991b1b) !important;
      color: white !important;
      border: 2px solid #ef4444 !important;
      border-radius: 8px !important;
      font-family: 'Rajdhani', sans-serif !important;
      font-size: 16px !important;
      font-weight: 700 !important;
      letter-spacing: 2px !important;
      box-shadow: 0 0 20px rgba(239,68,68,0.3) !important;
      transition: all .2s !important;
  }}
  div[data-testid="stButton"] button[kind="secondary"]:hover {{
      box-shadow: 0 0 35px rgba(239,68,68,0.6) !important;
      transform: scale(1.02) !important;
  }}

  /* ── Anomaly badge ── */
  .anomaly-normal {{ color:{CLR_GREEN}; }}
  .anomaly-alert  {{ color:{CLR_RED};   }}

  /* ── Header ── */
  .main-header {{
      background: linear-gradient(135deg, rgba(0,212,255,0.08), rgba(16,185,129,0.05));
      border: 1px solid rgba(0,212,255,0.15);
      border-radius: 16px;
      padding: 24px 32px;
      margin-bottom: 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
  }}
  .header-title {{
      font-family: 'Rajdhani', sans-serif;
      font-size: 28px;
      font-weight: 700;
      letter-spacing: 3px;
      text-transform: uppercase;
      background: linear-gradient(90deg, {CLR_ACCENT}, {CLR_GREEN});
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
  }}
  .header-sub {{
      font-size: 12px;
      color: {CLR_MUTED};
      letter-spacing: 2px;
      margin-top: 4px;
  }}
  .live-dot {{
      width: 10px; height: 10px;
      border-radius: 50%;
      background: {CLR_GREEN};
      display: inline-block;
      margin-right: 6px;
      animation: pulse 1.5s infinite;
  }}
  @keyframes pulse {{
      0%,100% {{ box-shadow: 0 0 0 0 rgba(16,185,129,.6); }}
      50%      {{ box-shadow: 0 0 0 6px rgba(16,185,129,0); }}
  }}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=1)
def load_latest() -> dict | None:
    if not DATA_FILE.exists():
        return None
    try:
        with open(DATA_FILE) as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_data(ttl=2)
def load_history() -> pd.DataFrame:
    if not HISTORY_FILE.exists():
        return pd.DataFrame()
    try:
        with open(HISTORY_FILE) as f:
            records = json.load(f)
        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df.tail(300)           # last 300 s
    except Exception:
        return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
#  STATUS HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def health_status(score: float) -> tuple[str, str]:
    """Returns (label, css-class)."""
    if score >= 70:
        return "HEALTHY",  "green"
    elif score >= 40:
        return "WARNING",  "yellow"
    else:
        return "CRITICAL", "red"


def temp_status(temp: float) -> tuple[str, str]:
    if temp < 60:
        return "NOMINAL",  "green"
    elif temp < 80:
        return "ELEVATED", "yellow"
    else:
        return "CRITICAL", "red"


def vib_status(vib: float) -> tuple[str, str]:
    if vib < 2.5:
        return "STABLE",   "green"
    elif vib < 5.0:
        return "MODERATE", "yellow"
    else:
        return "SEVERE",   "red"


def rpm_status(rpm: float) -> tuple[str, str]:
    if rpm >= 2600:
        return "OPTIMAL",  "green"
    elif rpm >= 2200:
        return "REDUCED",  "yellow"
    else:
        return "LOW",      "red"


def color_for(cls: str) -> str:
    return {"green": CLR_GREEN, "yellow": CLR_YELLOW, "red": CLR_RED}.get(cls, CLR_MUTED)


# ═══════════════════════════════════════════════════════════════════════════════
#  AI PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════

def train_failure_model(df: pd.DataFrame) -> dict:
    """
    Fit a Linear Regression on elapsed_seconds vs tool_temperature to
    predict when temperature will hit FAILURE_TEMP.
    Returns a dict with: remaining_minutes, failure_prob, confidence, r2
    """
    result = {
        "remaining_minutes": None,
        "failure_prob"     : 0.0,
        "confidence"       : 0.0,
        "r2"               : 0.0,
    }

    needed = ["elapsed_seconds", "tool_temperature"]
    if df.empty or not all(c in df.columns for c in needed):
        return result
    if len(df) < 10:
        return result

    X = df[["elapsed_seconds"]].values
    y = df["tool_temperature"].values

    model = LinearRegression()
    model.fit(X, y)
    r2 = model.score(X, y)

    slope = model.coef_[0]
    intercept = model.intercept_

    # Solve: slope * t + intercept = FAILURE_TEMP  → t_fail
    if slope <= 0:
        result["remaining_minutes"] = 9999
        result["failure_prob"]      = 0.0
        result["confidence"]        = round(r2 * 100, 1)
        result["r2"]                = round(r2, 3)
        return result

    t_fail_s  = (FAILURE_TEMP - intercept) / slope
    t_now_s   = X[-1][0]
    remain_s  = max(0, t_fail_s - t_now_s)
    remain_m  = remain_s / 60.0

    # Failure probability based on current temp vs threshold
    curr_temp = float(y[-1])
    fail_prob = min(100, max(0, (curr_temp - 35) / (FAILURE_TEMP - 35) * 100))

    result["remaining_minutes"] = round(remain_m, 1)
    result["failure_prob"]      = round(fail_prob, 1)
    result["confidence"]        = round(max(0, r2) * 100, 1)
    result["r2"]                = round(r2, 3)
    return result


def run_anomaly_detection(df: pd.DataFrame) -> tuple[bool, float]:
    """
    Isolation Forest on [vibration, tool_temperature, spindle_rpm].
    Returns (is_anomaly, anomaly_score 0-1).
    """
    features = ["vibration", "tool_temperature", "spindle_rpm"]
    if df.empty or not all(c in df.columns for c in features) or len(df) < 20:
        return False, 0.0

    data = df[features].dropna().values
    scaler = StandardScaler()
    data_s = scaler.fit_transform(data)

    isoforest = IsolationForest(contamination=0.05, random_state=42, n_estimators=50)
    preds     = isoforest.fit_predict(data_s)
    scores    = isoforest.score_samples(data_s)   # lower = more anomalous

    # Normalise score to 0-1 anomaly probability (inverted)
    min_s, max_s = scores.min(), scores.max()
    if max_s == min_s:
        norm_score = 0.0
    else:
        norm_score = float((max_s - scores[-1]) / (max_s - min_s))

    is_anomaly = bool(preds[-1] == -1)
    return is_anomaly, round(norm_score, 3)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAINTENANCE RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def generate_recommendations(data: dict, pred: dict, anomaly: bool) -> list[dict]:
    recs = []
    wear = data.get("tool_wear_pct", 0)
    temp = data.get("tool_temperature", 0)
    vib  = data.get("vibration", 0)
    oee  = data.get("oee", 100)
    rm   = pred.get("remaining_minutes")

    if wear >= 75:
        recs.append({
            "icon": "🔴", "priority": "URGENT",
            "text": f"Tool wear at {wear:.1f}%. Schedule immediate tool replacement to prevent catastrophic failure.",
            "cls": "red"
        })
    elif wear >= 50:
        recs.append({
            "icon": "🟡", "priority": "HIGH",
            "text": f"Tool wear at {wear:.1f}%. Plan tool change within next maintenance window.",
            "cls": "yellow"
        })

    if temp >= 80:
        recs.append({
            "icon": "🌡️", "priority": "URGENT",
            "text": f"Temperature critical at {temp:.1f}°C. Check coolant flow and reduce spindle load immediately.",
            "cls": "red"
        })
    elif temp >= 65:
        recs.append({
            "icon": "🟡", "priority": "MEDIUM",
            "text": f"Elevated temperature ({temp:.1f}°C). Verify coolant pump operation and nozzle alignment.",
            "cls": "yellow"
        })

    if vib >= 5.0:
        recs.append({
            "icon": "📳", "priority": "HIGH",
            "text": f"Severe vibration ({vib:.2f} mm/s²). Inspect tool holder, collet, and workpiece clamping.",
            "cls": "red"
        })
    elif vib >= 2.5:
        recs.append({
            "icon": "〰️", "priority": "MEDIUM",
            "text": f"Moderate chatter detected ({vib:.2f} mm/s²). Review cutting parameters and tool extension length.",
            "cls": "yellow"
        })

    if rm is not None and rm < 5:
        recs.append({
            "icon": "⏱️", "priority": "URGENT",
            "text": f"AI model predicts failure in ~{rm:.1f} min. Initiate controlled shutdown procedure.",
            "cls": "red"
        })
    elif rm is not None and rm < 15:
        recs.append({
            "icon": "🕐", "priority": "HIGH",
            "text": f"Estimated {rm:.1f} min remaining before thermal failure. Begin preparation for tool change.",
            "cls": "yellow"
        })

    if oee < 60:
        recs.append({
            "icon": "📉", "priority": "MEDIUM",
            "text": f"OEE at {oee:.1f}% — below target. Review spindle speed settings and material feed rate.",
            "cls": "yellow"
        })

    if anomaly:
        recs.append({
            "icon": "⚠️", "priority": "INVESTIGATE",
            "text": "Isolation Forest detected an anomalous sensor pattern. Cross-check with maintenance log.",
            "cls": "yellow"
        })

    if not recs:
        recs.append({
            "icon": "✅", "priority": "OK",
            "text": "All systems nominal. Continue scheduled operation. Next PM due at 80% tool wear.",
            "cls": "green"
        })

    return recs


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOTLY CHART FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

def make_trend_chart(
    df: pd.DataFrame,
    y_col: str,
    title: str,
    color: str,
    unit: str,
    warn_line: float | None = None,
    crit_line: float | None = None,
) -> go.Figure:
    fig = go.Figure()

    if not df.empty and y_col in df.columns:
        x = df["timestamp"]
        y = df[y_col]

        # Gradient fill
        fig.add_trace(go.Scatter(
            x=x, y=y,
            mode="lines",
            line=dict(color=color, width=2.5, shape="spline", smoothing=1.2),
            fill="tozeroy",
            fillcolor=f"rgba({_hex_to_rgb(color)},0.08)",
            name=title,
            hovertemplate=f"<b>%{{y:.2f}} {unit}</b><br>%{{x|%H:%M:%S}}<extra></extra>",
        ))

        # Warning line
        if warn_line is not None:
            fig.add_hline(
                y=warn_line, line_dash="dot", line_color=CLR_YELLOW,
                line_width=1,
                annotation_text="WARN", annotation_font_color=CLR_YELLOW,
                annotation_font_size=10,
            )

        # Critical line
        if crit_line is not None:
            fig.add_hline(
                y=crit_line, line_dash="dash", line_color=CLR_RED,
                line_width=1.5,
                annotation_text="CRIT", annotation_font_color=CLR_RED,
                annotation_font_size=10,
            )

    fig.update_layout(
        template=PLOT_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=CLR_CHART_BG,
        margin=dict(l=10, r=10, t=30, b=10),
        height=210,
        title=dict(text=title, font=dict(family="Rajdhani", size=13,
                                          color=CLR_MUTED), x=0.01),
        xaxis=dict(
            showgrid=False, zeroline=False,
            tickfont=dict(size=10, color=CLR_MUTED),
            showticklabels=True,
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(31,41,55,0.8)",
            zeroline=False,
            tickfont=dict(size=10, color=CLR_MUTED),
        ),
        showlegend=False,
        font=dict(family="Exo 2", color=CLR_TEXT),
    )
    return fig


def _hex_to_rgb(h: str) -> str:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"{r},{g},{b}"


def make_gauge(value: float, title: str, max_val: float = 100,
               thresholds: tuple = (40, 70)) -> go.Figure:
    lo, hi = thresholds
    color  = CLR_GREEN if value >= hi else (CLR_YELLOW if value >= lo else CLR_RED)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": title, "font": {"size": 12, "color": CLR_MUTED,
                                        "family": "Rajdhani"}},
        number={"font": {"size": 28, "color": color, "family": "Share Tech Mono"}},
        gauge={
            "axis": {"range": [0, max_val], "tickcolor": CLR_MUTED,
                     "tickfont": {"size": 9}},
            "bar" : {"color": color, "thickness": 0.25},
            "bgcolor" : CLR_CHART_BG,
            "borderwidth": 0,
            "steps": [
                {"range": [0,   lo], "color": "rgba(239,68,68,0.12)"},
                {"range": [lo,  hi], "color": "rgba(245,158,11,0.10)"},
                {"range": [hi, max_val], "color": "rgba(16,185,129,0.10)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.8,
                "value": value,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=30, b=10),
        height=180,
        font=dict(family="Exo 2"),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
#  PDF REPORT
# ═══════════════════════════════════════════════════════════════════════════════

def generate_pdf_report(data: dict, pred: dict, recs: list, anomaly: bool) -> bytes:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors as rl_colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, HRFlowable)
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
    except ImportError:
        return b""

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Title", parent=styles["Title"],
                                  fontSize=20, textColor=rl_colors.HexColor("#00d4ff"),
                                  alignment=TA_CENTER, spaceAfter=6)
    sub_style   = ParagraphStyle("Sub", parent=styles["Normal"],
                                  fontSize=9,  textColor=rl_colors.grey,
                                  alignment=TA_CENTER, spaceAfter=20)
    h2_style    = ParagraphStyle("H2", parent=styles["Heading2"],
                                  fontSize=12, textColor=rl_colors.HexColor("#00d4ff"),
                                  spaceBefore=14, spaceAfter=6)
    body_style  = ParagraphStyle("Body", parent=styles["Normal"],
                                  fontSize=9, leading=14)

    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    story = [
        Paragraph("CNC MILLING MACHINE DIGITAL TWIN", title_style),
        Paragraph(f"Diagnostic Report — Generated {now}", sub_style),
        HRFlowable(width="100%", thickness=1, color=rl_colors.HexColor("#1f2937")),
        Spacer(1, 12),
    ]

    # ── Live Sensor Snapshot ─────────────────────────────────────────────────
    story.append(Paragraph("LIVE SENSOR SNAPSHOT", h2_style))
    sensor_rows = [
        ["Parameter", "Value", "Unit", "Status"],
        ["Spindle RPM",     data.get("spindle_rpm",    "—"), "RPM",   rpm_status(data.get("spindle_rpm", 3000))[0]],
        ["Tool Temperature",data.get("tool_temperature","—"), "°C",   temp_status(data.get("tool_temperature",35))[0]],
        ["Vibration",       data.get("vibration",       "—"), "mm/s²",vib_status(data.get("vibration",0.5))[0]],
        ["Health Score",    f"{data.get('health_score','—')}/100", "", health_status(data.get("health_score",100))[0]],
        ["OEE",             f"{data.get('oee','—')}%", "", ""],
        ["Tool Wear",       f"{data.get('tool_wear_pct','—')}%", "", ""],
    ]
    tbl = Table(sensor_rows, colWidths=[5*cm, 4*cm, 3*cm, 4*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0), rl_colors.HexColor("#0d1526")),
        ("TEXTCOLOR",   (0,0), (-1,0), rl_colors.HexColor("#00d4ff")),
        ("FONTSIZE",    (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),
         [rl_colors.HexColor("#111827"), rl_colors.HexColor("#0d1526")]),
        ("TEXTCOLOR",   (0,1), (-1,-1), rl_colors.HexColor("#e5e7eb")),
        ("GRID",        (0,0), (-1,-1), 0.3, rl_colors.HexColor("#1f2937")),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",  (0,0), (-1,-1), 6),
        ("BOTTOMPADDING",(0,0),(-1,-1), 6),
    ]))
    story += [tbl, Spacer(1, 12)]

    # ── AI Prediction ────────────────────────────────────────────────────────
    story.append(Paragraph("AI FAILURE PREDICTION", h2_style))
    rm = pred.get("remaining_minutes")
    pred_rows = [
        ["Metric", "Value"],
        ["Remaining Life",     f"{rm:.1f} min" if rm is not None else "N/A"],
        ["Failure Probability", f"{pred.get('failure_prob','—')} %"],
        ["Prediction Confidence", f"{pred.get('confidence','—')} %"],
        ["Anomaly Detected",   "YES ⚠️" if anomaly else "NO ✅"],
    ]
    tbl2 = Table(pred_rows, colWidths=[8*cm, 8*cm])
    tbl2.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0), rl_colors.HexColor("#0d1526")),
        ("TEXTCOLOR",   (0,0), (-1,0), rl_colors.HexColor("#00d4ff")),
        ("FONTSIZE",    (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),
         [rl_colors.HexColor("#111827"), rl_colors.HexColor("#0d1526")]),
        ("TEXTCOLOR",   (0,1), (-1,-1), rl_colors.HexColor("#e5e7eb")),
        ("GRID",        (0,0), (-1,-1), 0.3, rl_colors.HexColor("#1f2937")),
        ("TOPPADDING",  (0,0), (-1,-1), 6),
        ("BOTTOMPADDING",(0,0),(-1,-1), 6),
    ]))
    story += [tbl2, Spacer(1, 12)]

    # ── Maintenance Recommendations ──────────────────────────────────────────
    story.append(Paragraph("MAINTENANCE RECOMMENDATIONS", h2_style))
    for r in recs:
        story.append(Paragraph(
            f"[{r['priority']}] {r['icon']}  {r['text']}",
            body_style
        ))
        story.append(Spacer(1, 4))

    story += [Spacer(1, 20),
              HRFlowable(width="100%", thickness=0.5, color=rl_colors.HexColor("#1f2937")),
              Paragraph("Generated by CNC Digital Twin — Powered by AI",
                        ParagraphStyle("Footer", parent=styles["Normal"],
                                        fontSize=7, textColor=rl_colors.grey,
                                        alignment=TA_CENTER, spaceBefore=8))]

    doc.build(story)
    return buf.getvalue()


# ═══════════════════════════════════════════════════════════════════════════════
#  SIMULATOR PROCESS MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def _simulator_running() -> bool:
    """Check if simulator.py is still alive (crude but cross-platform)."""
    import subprocess
    try:
        result = subprocess.run(
            ["pgrep", "-f", "simulator.py"],
            capture_output=True, text=True
        )
        return result.returncode == 0
    except Exception:
        return DATA_FILE.exists()


def start_simulator_if_needed():
    """Launch simulator.py as a background subprocess if not running."""
    if not _simulator_running():
        sim_path = Path(__file__).parent / "simulator.py"
        if sim_path.exists():
            subprocess.Popen(
                [sys.executable, str(sim_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(1.5)   # give it a moment to write first data


# ═══════════════════════════════════════════════════════════════════════════════
#  KPI CARD HTML
# ═══════════════════════════════════════════════════════════════════════════════

def kpi_card(label: str, value: str, unit: str, badge_text: str, badge_cls: str) -> str:
    val_color = color_for(badge_cls)
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="color:{val_color}">
            {value}<span class="kpi-unit">{unit}</span>
        </div>
        <div><span class="kpi-badge badge-{badge_cls}">{badge_text}</span></div>
    </div>
    """


def progress_bar(pct: float, color: str, height: int = 8) -> str:
    w = min(100, max(0, pct))
    return f"""
    <div class="bar-wrap" style="height:{height}px">
      <div class="bar-fill" style="width:{w:.1f}%;background:{color};height:{height}px"></div>
    </div>
    """


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Auto-start simulator ───────────────────────────────────────────────────
    if "sim_started" not in st.session_state:
        start_simulator_if_needed()
        st.session_state["sim_started"] = True

    # ── Load data ──────────────────────────────────────────────────────────────
    data    = load_latest()
    hist_df = load_history()

    stopped = data.get("simulator_stopped", False) if data else False

    # ── HEADER ─────────────────────────────────────────────────────────────────
    live_indicator = (
        f'<span class="live-dot"></span>LIVE'
        if (data and not stopped)
        else '<span style="color:#6b7280">● OFFLINE</span>'
    )
    ts = data.get("timestamp", "—")[:19].replace("T", " ") if data else "—"

    st.markdown(f"""
    <div class="main-header">
      <div>
        <div class="header-title">⚙ CNC Milling Machine Digital Twin</div>
        <div class="header-sub">INDUSTRIAL MONITORING &amp; PREDICTIVE MAINTENANCE PLATFORM</div>
      </div>
      <div style="text-align:right">
        <div style="font-family:'Rajdhani',sans-serif;font-size:13px;color:#00d4ff">{live_indicator}</div>
        <div style="font-family:'Share Tech Mono',monospace;font-size:11px;color:#6b7280;margin-top:4px">
          UTC {ts}
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if not data or stopped:
        st.warning("⚡ Waiting for simulator data… Launch `python simulator.py` in a terminal.")
        st.stop()

    # ── Derived values ─────────────────────────────────────────────────────────
    rpm        = data.get("spindle_rpm",      3000.0)
    temp       = data.get("tool_temperature",   35.0)
    vib        = data.get("vibration",           0.5)
    health     = data.get("health_score",       100.0)
    oee        = data.get("oee",                100.0)
    wear_pct   = data.get("tool_wear_pct",        0.0)
    fail_prob  = data.get("failure_prob",          0.0)

    hs_lbl, hs_cls = health_status(health)
    ts_lbl, ts_cls = temp_status(temp)
    vs_lbl, vs_cls = vib_status(vib)
    rs_lbl, rs_cls = rpm_status(rpm)

    # ── AI models ──────────────────────────────────────────────────────────────
    pred    = train_failure_model(hist_df)
    is_anom, anom_score = run_anomaly_detection(hist_df)

    # ── Maintenance recommendations ────────────────────────────────────────────
    recs = generate_recommendations(data, pred, is_anom)

    # ════════════════════════════════════════════════════════════════════════════
    #  ROW 1 – KPI CARDS
    # ════════════════════════════════════════════════════════════════════════════
    st.markdown('<div class="section-title">LIVE SENSOR TELEMETRY</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card("Spindle RPM",  f"{rpm:,.0f}", "RPM",   rs_lbl, rs_cls), unsafe_allow_html=True)
    c2.markdown(kpi_card("Temperature",  f"{temp:.1f}", "°C",    ts_lbl, ts_cls), unsafe_allow_html=True)
    c3.markdown(kpi_card("Vibration",    f"{vib:.3f}",  "mm/s²", vs_lbl, vs_cls), unsafe_allow_html=True)
    c4.markdown(kpi_card("Health Score", f"{health:.0f}", "/100", hs_lbl, hs_cls), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════════
    #  ROW 2 – Gauge KPIs (OEE · Tool Wear · Anomaly)
    # ════════════════════════════════════════════════════════════════════════════
    st.markdown('<div class="section-title">PRODUCTION EFFICIENCY</div>', unsafe_allow_html=True)
    g1, g2, g3, g4 = st.columns(4)

    with g1:
        st.plotly_chart(make_gauge(oee, "OEE %", 100, (60, 80)),
                        use_container_width=True, key="oee_gauge")
    with g2:
        st.plotly_chart(make_gauge(wear_pct, "Tool Wear %", 100, (30, 60)),
                        use_container_width=True, key="wear_gauge")
    with g3:
        st.plotly_chart(make_gauge(health, "Health Score", 100, (40, 70)),
                        use_container_width=True, key="health_gauge")
    with g4:
        # Anomaly score gauge (0 = no anomaly, 100 = extreme anomaly – invert thresholds)
        anom_display = round(anom_score * 100, 1)
        anom_colour  = CLR_RED if is_anom else CLR_GREEN
        st.markdown(f"""
        <div class="panel" style="text-align:center;padding:16px 10px;">
          <div class="kpi-label" style="margin-bottom:10px;">ANOMALY DETECTION</div>
          <div style="font-size:40px;margin-bottom:8px;">
            {'⚠️' if is_anom else '✅'}
          </div>
          <div style="font-family:'Share Tech Mono',monospace;font-size:22px;color:{anom_colour}">
            {'ANOMALY' if is_anom else 'NORMAL'}
          </div>
          <div style="font-size:11px;color:{CLR_MUTED};margin-top:6px">
            Score: {anom_display:.0f} / 100
          </div>
          {progress_bar(anom_display, anom_colour, 6)}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════════
    #  ROW 3 – TREND CHARTS
    # ════════════════════════════════════════════════════════════════════════════
    st.markdown('<div class="section-title">REAL-TIME TREND ANALYSIS</div>', unsafe_allow_html=True)
    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        st.plotly_chart(
            make_trend_chart(hist_df, "tool_temperature", "Temperature", CLR_RED, "°C",
                             warn_line=65, crit_line=FAILURE_TEMP),
            use_container_width=True, key="temp_chart"
        )
    with ch2:
        st.plotly_chart(
            make_trend_chart(hist_df, "vibration", "Vibration", CLR_YELLOW, "mm/s²",
                             warn_line=2.5, crit_line=5.0),
            use_container_width=True, key="vib_chart"
        )
    with ch3:
        st.plotly_chart(
            make_trend_chart(hist_df, "spindle_rpm", "Spindle RPM", CLR_ACCENT, "RPM",
                             warn_line=2200, crit_line=1900),
            use_container_width=True, key="rpm_chart"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════════
    #  ROW 4 – AI PREDICTION  +  MAINTENANCE  +  EMERGENCY STOP
    # ════════════════════════════════════════════════════════════════════════════
    st.markdown('<div class="section-title">AI DIAGNOSTICS &amp; CONTROL</div>', unsafe_allow_html=True)
    left, mid, right = st.columns([1.1, 1.3, 0.8])

    # ── AI Prediction panel ────────────────────────────────────────────────────
    with left:
        rm = pred.get("remaining_minutes")
        rm_str  = f"{rm:.1f} min" if rm is not None else "Calculating…"
        rm_color = CLR_GREEN if (rm or 999) > 15 else (CLR_YELLOW if (rm or 999) > 5 else CLR_RED)
        conf = pred.get("confidence", 0)

        st.markdown(f"""
        <div class="panel">
          <div class="kpi-label" style="margin-bottom:14px;">AI FAILURE PREDICTION  ·  LINEAR REGRESSION</div>

          <div class="pred-row">
            <span class="pred-label">Remaining Life</span>
            <span class="pred-val" style="color:{rm_color}">{rm_str}</span>
          </div>

          <div class="pred-row">
            <span class="pred-label">Failure Probability</span>
            <span class="pred-val" style="color:{CLR_RED}">{pred.get('failure_prob','—')} %</span>
          </div>
          <div style="margin-bottom:8px">{progress_bar(pred.get('failure_prob',0), CLR_RED)}</div>

          <div class="pred-row">
            <span class="pred-label">Prediction Confidence</span>
            <span class="pred-val" style="color:{CLR_GREEN}">{conf} %</span>
          </div>
          <div style="margin-bottom:8px">{progress_bar(conf, CLR_GREEN)}</div>

          <div class="pred-row">
            <span class="pred-label">Model R²</span>
            <span class="pred-val" style="color:{CLR_MUTED};font-size:16px">{pred.get('r2','—')}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Maintenance panel ──────────────────────────────────────────────────────
    with mid:
        priority_colors = {
            "URGENT":      CLR_RED,
            "HIGH":        CLR_RED,
            "MEDIUM":      CLR_YELLOW,
            "INVESTIGATE": CLR_YELLOW,
            "OK":          CLR_GREEN,
        }
        items_html = ""
        for r in recs:
            pc = priority_colors.get(r["priority"], CLR_MUTED)
            items_html += f"""
            <div class="maint-item">
              <span class="maint-icon">{r['icon']}</span>
              <span class="maint-text">{r['text']}</span>
              <span class="maint-priority" style="background:rgba(0,0,0,0.3);
                    color:{pc};border:1px solid {pc}30">{r['priority']}</span>
            </div>
            """
        st.markdown(f"""
        <div class="panel">
          <div class="kpi-label" style="margin-bottom:10px;">MAINTENANCE RECOMMENDATIONS</div>
          {items_html}
        </div>
        """, unsafe_allow_html=True)

    # ── Emergency stop + PDF ───────────────────────────────────────────────────
    with right:
        st.markdown("""
        <div class="panel" style="text-align:center">
          <div class="kpi-label" style="margin-bottom:12px;">MACHINE CONTROL</div>
        """, unsafe_allow_html=True)

        if st.button("🛑  EMERGENCY STOP", type="secondary", use_container_width=True):
            ok = publish_stop()
            # Also write stop sentinel directly (covers non-MQTT usage)
            if DATA_FILE.exists():
                with open(DATA_FILE) as f:
                    d = json.load(f)
                d["simulator_stopped"] = True
                with open(DATA_FILE, "w") as f:
                    json.dump(d, f)
            if ok:
                st.error("🛑 STOP command sent via MQTT.")
            else:
                st.error("🛑 Stop sentinel written (MQTT broker unreachable).")
            time.sleep(1)
            st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

        # ── PDF Report ─────────────────────────────────────────────────────────
        st.markdown("""<div class="kpi-label" style="margin:8px 0 6px">REPORTS</div>""",
                    unsafe_allow_html=True)

        if st.button("📄  Generate PDF Report", use_container_width=True):
            pdf_bytes = generate_pdf_report(data, pred, recs, is_anom)
            if pdf_bytes:
                st.download_button(
                    label="⬇  Download Report",
                    data=pdf_bytes,
                    file_name=f"cnc_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                st.warning("reportlab not installed. Run: pip install reportlab")

        st.markdown("</div>", unsafe_allow_html=True)

        # ── MQTT status indicator ──────────────────────────────────────────────
        broker = get_broker_status()
        broker_color = CLR_GREEN if broker["connected"] else CLR_MUTED
        broker_label = "MQTT CONNECTED" if broker["connected"] else "MQTT OFFLINE"
        st.markdown(f"""
        <div style="margin-top:14px;text-align:center;
                    font-family:'Rajdhani',sans-serif;font-size:11px;
                    color:{broker_color};letter-spacing:1.5px">
          ◉ {broker_label}
        </div>
        """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════════
    #  ROW 5 – History table
    # ════════════════════════════════════════════════════════════════════════════
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("📋  Sensor Log (last 30 readings)", expanded=False):
        if not hist_df.empty:
            show_cols = ["timestamp", "spindle_rpm", "tool_temperature",
                         "vibration", "health_score", "oee", "tool_wear_pct"]
            available = [c for c in show_cols if c in hist_df.columns]
            display_df = hist_df[available].tail(30).sort_values(
                "timestamp", ascending=False).reset_index(drop=True)
            st.dataframe(display_df, use_container_width=True, height=280)
        else:
            st.info("No history yet.")

    # ════════════════════════════════════════════════════════════════════════════
    #  AUTO-REFRESH
    # ════════════════════════════════════════════════════════════════════════════
    time.sleep(REFRESH_MS / 1000)
    st.rerun()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
