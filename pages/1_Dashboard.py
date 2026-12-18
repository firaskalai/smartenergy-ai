import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database import db_manager
from services import analytics_service as an
from services import anomaly_service as av
from utils import ui
from utils.helpers import DAY_SHORT_FR, MONTH_SHORT_FR, fmt_int, fmt_kwh
from utils.validators import TARGET_COL

ui.page_header("Tableau de bord", "Vue d'ensemble de la consommation et état du moteur de prédiction Spark")
ui.synthetic_banner()
status = ui.model_status()


def model_section() -> None:
    st.subheader("État du modèle de calcul")
    if status["ok"]:
        b = status["bundle"]
        ui.kpi_row([
            ("Modèle chargé", "Oui", f"{b.model_class}", "green"),
            ("Modèle utilisé", b.model_class.replace("RegressionModel", ""), f"sauvegardé le {b.saved_at}", "blue"),
            ("Version Spark", b.runtime_spark_version, f"modèle sauvegardé avec Spark {b.saved_spark_version} · Java {b.java_major}", "blue"),
            ("Moteur de calcul", "Opérationnel", f"test réel : {b.self_test_kwh:.1f} kWh", "green"),
        ])
        for w in b.warnings:
            st.warning(w)
    else:
        ui.kpi_row([("Modèle chargé", "Non", "modèle indisponible", "red", "\u2198"), ("Modèle utilisé", "—", "", "red", "\u2198"),
                    ("Version Spark", "—", "", "red", "\u2198"), ("Moteur de calcul", "Arrêté", "voir l'erreur ci-dessous", "red", "\u2198")])
        st.error(f"**{status['error']}**")
        st.info("Copiez le PipelineModel sauvegardé dans `model/electricity_model/` (dossiers `metadata/` et `stages/`), "
                "puis rechargez. Aucune prédiction fictive n'est affichée.")
    if st.button("Recharger le modèle", key="reload_model"):
        ui.reload_model()
        st.rerun()


active = ui.get_active_dataset()
if active is None:
    model_section()
    st.stop()
df_all, label, _ = active
st.caption(f"Source des données : **{label}**")

tmin, tmax = df_all["timestamp"].min().date(), df_all["timestamp"].max().date()
with st.container(border=True, key="card_filters"):
    c1, c2 = st.columns([2, 1])
    with c1:
        rng = st.date_input("Période", value=(tmin, tmax), min_value=tmin, max_value=tmax, key="dash_range")
    with c2:
        gran = st.radio("Granularité de la courbe", ["Heure", "Jour", "Semaine", "Mois"], index=1, horizontal=True, key="dash_gran")
if isinstance(rng, (tuple, list)) and len(rng) == 2:
    start, end = rng
else:
    start = end = rng[0] if isinstance(rng, (tuple, list)) else rng
mask = (df_all["timestamp"].dt.date >= start) & (df_all["timestamp"].dt.date <= end)
df = df_all[mask]
if df.empty:
    st.warning("Aucune donnée sur cette période.")
    model_section()
    st.stop()

k = an.kpis(df)
last = db_manager.last_prediction()
n_pred = db_manager.count_predictions()
try:
    n_anom = av.summarize(av.detect_anomalies(df), len(df))
except Exception:  # la détection ne doit jamais bloquer le tableau de bord
    n_anom = None

st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
ui.kpi_row([
    ("Consommation totale", fmt_kwh(k["total_kwh"], 0), f"{fmt_int(k['n'])} mesures", "green"),
    ("Consommation moyenne", fmt_kwh(k["mean_kwh"]), f"écart-type {k['std_kwh']:.1f} kWh", "green"),
    ("Énergie prédite", fmt_kwh(last["predicted_kwh"]) if last else "—", "dernière prédiction" if last else "aucune pour l'instant", "green"),
    ("Anomalies", fmt_int(n_anom["count"]) if n_anom else "—", f"{n_anom['share_pct']:.1f} % des mesures" if n_anom else "non calculées", "amber", "\u2198"),
    ("Pic de consommation", fmt_kwh(k["max_kwh"]), f"{k['max_at']:%d/%m/%Y %Hh}" if k["max_at"] is not None else "", "amber", "\u2198"),
    ("Prédictions réalisées", fmt_int(n_pred), "historique SQLite", "green"),
])

freq = {"Heure": "h", "Jour": "D", "Semaine": "W", "Mois": "MS"}[gran]
series = an.resample_series(df, freq)


def _delta(values: pd.Series) -> float | None:
    v = values.dropna()
    if len(v) < 4:
        return None
    first, second = v.iloc[: len(v) // 2].mean(), v.iloc[len(v) // 2:].mean()
    return (second - first) / first * 100.0 if first else None


main, side = st.columns([2.15, 1])
with main:
    fig = go.Figure(go.Scatter(x=series["timestamp"], y=series["mean_kwh"], mode="lines", line=dict(color=ui.BLUE, width=2, shape="spline"),
                               fill="tozeroy", fillcolor="rgba(16,168,117,.12)", name="Moyenne (kWh)"))
    if len(series) > 8:
        fig.add_trace(go.Scatter(x=series["timestamp"], y=series["mean_kwh"].rolling(max(3, len(series) // 40), min_periods=1).mean(),
                                 mode="lines", line=dict(color=ui.DARK_GREEN, width=2, shape="spline"), name="Tendance (moyenne mobile)"))
    fig.update_yaxes(title=None)
    title = (f"<b>{fmt_kwh(k['mean_kwh'])}</b> moyenne<br><span style='font-size:12px;color:#9CA3AF'>"
             f"Évolution de la consommation · par {gran.lower()}</span>")
    ui.show(ui.style_fig(fig, 400, title))

    a, b = st.columns(2)
    with a:
        w = an.with_calendar(df)
        bins = pd.cut(w["_hour"], [-1, 5, 11, 17, 23], labels=["Nuit (0-6h)", "Matin (6-12h)", "Après-midi (12-18h)", "Soir (18-24h)"])
        share = w.groupby(bins, observed=False)[TARGET_COL].sum()
        pie = go.Figure(go.Pie(labels=share.index.astype(str), values=share.values, hole=0.72, sort=False, textinfo="percent",
                               marker=dict(colors=["#14532D", "#10A875", "#6EE7B7", "#B8860B"])))
        pie.update_layout(legend=dict(orientation="v", y=0.5, x=1.0))
        ui.show(ui.style_fig(pie, 320, "Répartition de la consommation"))
    with b:
        d = an.mean_by(df, "_dow")
        d["jour"] = d["key"].astype(int).map(lambda i: DAY_SHORT_FR[i])
        d["type"] = d["key"].astype(int).map(lambda i: "Week-end" if i >= 5 else "Semaine")
        bar = px.bar(d, x="jour", y="mean_kwh", color="type", labels={"mean_kwh": "kWh moyen", "jour": ""},
                     color_discrete_map={"Semaine": "#10A875", "Week-end": "#14532D"})
        bar.update_traces(width=0.35)
        bar.update_layout(legend_title_text="")
        ui.show(ui.style_fig(bar, 320, "Consommation moyenne par jour de la semaine"))

with side:
    ui.spark_card("Consommation moyenne", fmt_kwh(k["mean_kwh"]), series["mean_kwh"], _delta(series["mean_kwh"]), "(2ᵉ moitié vs 1ʳᵉ)")
    ui.spark_card("Énergie totale par période", fmt_kwh(k["total_kwh"], 0), series["total_kwh"], _delta(series["total_kwh"]), "(2ᵉ moitié vs 1ʳᵉ)")
    hist = db_manager.list_predictions(limit=4)
    items = []
    for _, r in hist.iterrows():
        items.append((f"Prédiction : {fmt_kwh(r['predicted_kwh'])}", str(r["created_at"])[:16].replace("T", " ") + " UTC"))
    ui.activity_card("Activités récentes", items, "Aucune prédiction enregistrée pour l'instant.")

left, right = st.columns(2)
with left:
    h = an.mean_by(df, "_hour")
    ui.show(ui.style_fig(px.bar(h, x="key", y="mean_kwh", labels={"key": "Heure", "mean_kwh": "kWh moyen"},
                                color_discrete_sequence=[ui.BLUE]), 320, "Consommation moyenne par heure"))
with right:
    m = an.mean_by(df, "_month")
    m["mois"] = m["key"].astype(int).map(lambda i: MONTH_SHORT_FR[i - 1])
    ui.show(ui.style_fig(px.bar(m, x="mois", y="mean_kwh", labels={"mean_kwh": "kWh moyen", "mois": ""},
                                color_discrete_sequence=[ui.DARK_GREEN]), 320, "Consommation moyenne par mois"))

fig = px.histogram(df, x=TARGET_COL, nbins=50, labels={TARGET_COL: "Consommation horaire (kWh)"}, color_discrete_sequence=[ui.BLUE])
fig.update_yaxes(title="Nombre de mesures")
ui.show(ui.style_fig(fig, 300, "Distribution des consommations"))

model_section()
