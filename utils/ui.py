"""Aides Streamlit : style, cartes, chargement mis en cache du moteur Spark et des données.

La logique métier reste dans `services/` ; ce module ne contient que de la présentation et du cache.
"""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from services import analytics_service as an
from services import spark_service
from services.prediction_service import PredictionService
from services.spark_service import SparkServiceError
from utils.helpers import PROJECT_ROOT, SYNTHETIC_NOTICE, get_data_path, get_model_path, safe_message

ASSETS = PROJECT_ROOT / "assets"
BLUE, GREEN, AMBER, RED = "#10A875", "#14532D", "#B8860B", "#E5484D"
DARK_GREEN, MINT = "#14532D", "#6EE7B7"
DEFAULT_LABEL = "Jeu de données du projet (electricity_consumption.csv)"


# ----------------------------------------------------------------------------- style
def inject_css(dark: bool = False) -> None:
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    if dark:
        css += """
        :root { color-scheme: dark; }
        .stApp { --app-bg:#0E1512; --surface:#16201B; --soft:#1B2A23; --text:#E6EDE9; --muted:#7F948A; --sub:#9FB3A9;
                 --line:rgba(255,255,255,.07); --shadow:0 2px 16px rgba(0,0,0,.35); background:#0E1512; color:#E6EDE9; }
        h1,h2,h3,h4,p,label,.stMarkdown { color:#E6EDE9; }
        [data-testid="stSidebar"] { background:#111A16; }
        .se-notice { background:rgba(245,158,11,.1); color:#FCD34D; }
        .se-chip.blue,.se-chip.green { background:rgba(16,168,117,.18); color:#6EE7B7; }
        [data-testid="stJson"],[data-testid="stJson"] .react-json-view,[data-testid="stCode"],[data-testid="stCode"] pre,
        .stCodeBlock,.stCodeBlock pre,[data-testid="stCodeBlock"],[data-testid="stCodeBlock"] pre { background:#16201B !important; color:#E6EDE9 !important; border-radius:12px; }
        [data-testid="stJson"] span { color:#E6EDE9 !important; }
        [data-testid="stJson"] .string-value { color:#6EE7B7 !important; }
        [data-testid="stJson"] .int-value,[data-testid="stJson"] .float-value { color:#67E8F9 !important; }
        [data-testid="stJson"] svg { fill:#9FB3A9 !important; }
        [data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stDateInput"] input,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,[data-testid="stTextArea"] textarea,
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div { background:#1B2A23 !important; color:#E6EDE9 !important; }
        [data-baseweb="popover"] [role="listbox"],[data-baseweb="menu"] { background:#1B2A23 !important; color:#E6EDE9 !important; }
        [data-testid="stFileUploader"] section,[data-testid="stFileUploaderDropzone"] { background:#16201B !important; color:#E6EDE9 !important; }
        [data-testid="stDataFrame"],[data-testid="stTable"] table,[data-testid="stTable"] th,[data-testid="stTable"] td { background:#16201B !important; color:#E6EDE9 !important; }
        [data-testid="stDataFrame"] { --gdg-bg-cell:#16201B; --gdg-bg-header:#1B2A23; --gdg-text-dark:#E6EDE9; --gdg-text-header:#9FB3A9; --gdg-border-color:rgba(255,255,255,.08); }
        .stButton > button,.stDownloadButton > button { background:#1B2A23; color:#E6EDE9; }
        """
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="se-hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def topbar(page_title: str) -> None:
    """Barre supérieure commune : fil d'Ariane, source de données active, identité de l'application."""
    label = st.session_state.get("active_label", DEFAULT_LABEL).split(" (")[0]
    st.markdown(f'<div class="se-topbar"><div class="se-crumb">SmartEnergy / <b>{html.escape(page_title)}</b></div>'
                f'<div class="se-user"><span class="se-pill">{html.escape(label)}</span><div class="se-avatar">SE</div>'
                f'<div><b>SmartEnergy</b><span>Analyse énergétique</span></div></div></div>', unsafe_allow_html=True)


def synthetic_banner() -> None:
    st.markdown(f'<div class="se-notice">⚠️ {SYNTHETIC_NOTICE.replace("**", "")}</div>', unsafe_allow_html=True)


_RING = {"blue": "#10A875", "green": "#10A875", "amber": "#B8860B", "red": "#E5484D"}


def kpi(label: str, value: str, sub: str = "", tone: str = "blue", icon: str = "\u2197") -> str:
    c = _RING.get(tone, "#10A875")
    ring = (f'<svg width="58" height="58" viewBox="0 0 58 58"><circle cx="29" cy="29" r="25" fill="none" stroke="{c}" '
            f'stroke-width="2.6" stroke-linecap="round" stroke-dasharray="125 32" transform="rotate(-70 29 29)"/>'
            f'<text x="29" y="35" text-anchor="middle" font-size="17" fill="{c}">{icon}</text></svg>')
    return (f'<div class="se-kpi {tone}">{ring}<div><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(value)}</div><div class="sub">{html.escape(sub)}</div></div></div>')


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        col.markdown(kpi(*item), unsafe_allow_html=True)


def chip(text: str, tone: str = "blue") -> str:
    return f'<span class="se-chip {tone}">{html.escape(text)}</span>'


def spark_card(label: str, value: str, values, delta_pct: float | None = None, delta_label: str = "") -> None:
    """Carte de synthèse avec courbe (valeurs réelles uniquement)."""
    vals = [float(v) for v in values if pd.notna(v)]
    svg = ""
    if len(vals) >= 2:
        if len(vals) > 40:
            vals = [vals[int(i)] for i in pd.Series(range(40)).mul((len(vals) - 1) / 39).round()]
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        pts = [(i * 400 / (len(vals) - 1), 12 + (1 - (v - lo) / span) * 60) for i, v in enumerate(vals)]
        d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            d += f" Q{x0:.1f},{y0:.1f} {(x0 + x1) / 2:.1f},{(y0 + y1) / 2:.1f}"
        d += f" T{pts[-1][0]:.1f},{pts[-1][1]:.1f}"
        gid = f"g{abs(hash(label)) % 99999}"
        svg = (f'<svg viewBox="0 0 400 90" preserveAspectRatio="none"><defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
               f'<stop offset="0" stop-color="#10A875" stop-opacity=".35"/><stop offset="1" stop-color="#10A875" stop-opacity="0"/></linearGradient></defs>'
               f'<path d="{d} L400,90 L0,90 Z" fill="url(#{gid})"/><path d="{d}" fill="none" stroke="#10A875" stroke-width="2"/></svg>')
    delta = ""
    if delta_pct is not None:
        arrow, cls = ("\u2191", "") if delta_pct >= 0 else ("\u2193", " neg")
        delta = f'<div class="delta{cls}">{arrow} {abs(delta_pct):.1f} % {html.escape(delta_label)}</div>'
    st.markdown(f'<div class="se-spark"><div class="ico"><svg width="20" height="20" viewBox="0 0 20 20"><circle cx="10" cy="10" r="8" fill="none" '
                f'stroke="#10A875" stroke-width="1.6"/><path d="M7 13l6-6M8 7h5v5" fill="none" stroke="#10A875" stroke-width="1.6"/></svg></div>'
                f'<div class="label">{html.escape(label)}</div><div class="value">{html.escape(value)}</div>{delta}{svg}</div>',
                unsafe_allow_html=True)


def activity_card(title: str, items: list[tuple[str, str]], empty: str = "Aucune activité pour l'instant.") -> None:
    body = "".join(f'<div class="it"><b>{html.escape(t)}</b><span>{html.escape(w)}</span></div>' for t, w in items) \
        or f'<div class="empty">{html.escape(empty)}</div>'
    st.markdown(f'<div class="se-act"><h4>{html.escape(title)}</h4>{body}</div>', unsafe_allow_html=True)


def card(title: str, body: str, chips: str = "", source: str = "") -> None:
    src = f'<div class="src">{html.escape(source)}</div>' if source else ""
    st.markdown(f'<div class="se-card"><h4>{chips}{html.escape(title)}</h4><p>{html.escape(body)}</p>{src}</div>',
                unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    dark = bool(st.session_state.get("se_dark_mode", False))
    text_color = "#C9D6CF" if dark else "#4B5563"
    grid_color = "rgba(255,255,255,.08)" if dark else "rgba(16,24,40,.06)"
    hover_bg = "#1B2A23" if dark else "#FFFFFF"
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=text_color, family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        colorway=["#10A875", "#14532D", "#6EE7B7", "#B8860B", "#0EA5E9"],
        hoverlabel=dict(bgcolor=hover_bg, font_color=text_color),
        legend=dict(orientation="h", y=1.08, x=0),
        title=dict(text=title, x=0.01) if title else None,
    )
    fig.update_xaxes(gridcolor=grid_color, zeroline=False, color=text_color)
    fig.update_yaxes(gridcolor=grid_color, zeroline=False, color=text_color)
    return fig


def show(fig: go.Figure, **kw) -> None:
    st.plotly_chart(fig, width="stretch", **kw)


# ----------------------------------------------------------------------------- moteur Spark (cache)
@st.cache_resource(show_spinner="Chargement du modèle de calcul…")
def _cached_bundle(path_str: str):
    return spark_service.get_model_bundle(path_str)


def reload_model() -> None:
    _cached_bundle.clear()
    spark_service._bundle = None  # noqa: SLF001 — force un nouveau chargement depuis le dossier du modèle


def model_status() -> dict:
    """Statut du moteur de prédiction pour le tableau de bord (sans lever d'exception)."""
    try:
        bundle = _cached_bundle(str(get_model_path()))
        return {"ok": True, "bundle": bundle, "error": None}
    except SparkServiceError as exc:
        return {"ok": False, "bundle": None, "error": safe_message(exc)}
    except Exception as exc:  # erreur inattendue : message explicite, détails dans les logs
        return {"ok": False, "bundle": None, "error": f"Erreur inattendue : {safe_message(exc)[:300]}"}


def get_service() -> PredictionService | None:
    """PredictionService prêt à l'emploi, ou None après affichage d'une erreur explicite."""
    status = model_status()
    if not status["ok"]:
        st.error(f"**Moteur de prédiction indisponible.** {status['error']}")
        st.info("Aucune prédiction n'est fournie sans le PipelineModel Spark existant (model/electricity_model). "
                "Consultez le README, section « Emplacement du modèle ».")
        return None
    return PredictionService(status["bundle"])


# ----------------------------------------------------------------------------- données
@st.cache_data(show_spinner="Chargement des données…")
def _default_dataset(path_str: str, mtime: float):
    df = an.read_csv_any(path_str)
    return an.clean_dataframe(df)


def default_dataset() -> tuple[pd.DataFrame, dict] | None:
    path: Path = get_data_path()
    if not path.exists():
        st.error("Le fichier de données du projet est introuvable (data/electricity_consumption.csv).")
        return None
    return _default_dataset(str(path), path.stat().st_mtime)


def get_active_dataset() -> tuple[pd.DataFrame, str, dict] | None:
    """Jeu actif pour Dashboard / Anomalies / Recommandations / Rapports (par défaut : données du projet)."""
    if "active_df" in st.session_state:
        return st.session_state["active_df"], st.session_state["active_label"], st.session_state.get("active_report", {})
    loaded = default_dataset()
    if loaded is None:
        return None
    df, rep = loaded
    return df, DEFAULT_LABEL, rep


def set_active_dataset(df: pd.DataFrame, label: str, report: dict) -> None:
    st.session_state["active_df"] = df
    st.session_state["active_label"] = label
    st.session_state["active_report"] = report
    for key in ("active_pred", "anomalies", "recommendations"):
        st.session_state.pop(key, None)


def reset_active_dataset() -> None:
    for key in ("active_df", "active_label", "active_report", "active_pred", "anomalies", "recommendations"):
        st.session_state.pop(key, None)


def dataset_signature(df: pd.DataFrame, label: str) -> str:
    return f"{label}|{len(df)}|{df['timestamp'].min() if 'timestamp' in df else ''}"
