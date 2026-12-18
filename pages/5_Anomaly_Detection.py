import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from services import anomaly_service as av
from utils import ui
from utils.helpers import fmt_int, safe_message
from utils.validators import FEATURE_COLS

ui.page_header("Détection d'anomalies", "Consommations inhabituelles repérées par des méthodes statistiques transparentes")
ui.synthetic_banner()
st.info("Une consommation « inhabituelle » est un **écart statistique** par rapport à une référence (profil habituel ou prédiction). "
        "Ce n'est **pas** une panne ou un défaut avéré : il faut interpréter chaque cas avec le contexte.")

active = ui.get_active_dataset()
if active is None:
    st.stop()
df, label, _ = active
st.caption(f"Source des données : **{label}** · {fmt_int(len(df))} mesures")

c1, c2 = st.columns([2, 1])
method = c1.selectbox("Méthode", list(av.METHODS), format_func=lambda m: av.METHODS[m], key="anom_method")
is_iqr = method.startswith("iqr")
threshold = c2.slider("Coefficient IQR (k)" if is_iqr else "Seuil |z|", 1.0, 6.0, av.DEFAULT_THRESHOLD[method], 0.1, key=f"anom_thr_{method}")
st.caption({"iqr_context": "Référence = médiane de la même heure et du même type de jour ; anomalie si hors de [Q1 − k·IQR ; Q3 + k·IQR] du groupe.",
            "iqr_global": "Même règle IQR appliquée à toutes les mesures sans distinction.",
            "zscore_context": "Z-score = (valeur − moyenne du groupe) / écart-type du groupe ; groupe = heure × type de jour (semaine / week-end / férié).",
            "zscore_global": "Z-score calculé sur l'ensemble des mesures.",
            "model_residual": "Z-score du résidu (réel − prédit par le modèle Spark) : repère ce que le modèle n'explique pas."}[method])

predictions = None
if method == "model_residual":
    sig = ui.dataset_signature(df, label)
    cached = st.session_state.get("active_pred")
    if cached is None or cached[0] != sig:
        if any(c not in df.columns for c in FEATURE_COLS):
            st.error("Les 8 variables du modèle sont nécessaires pour cette méthode.")
            st.stop()
        svc = ui.get_service()
        if svc is None:
            st.stop()
        if st.button("Calculer les prédictions Spark pour ce jeu de données", type="primary", key="anom_pred"):
            try:
                with st.spinner("Prédiction avec Spark…"):
                    out = svc.predict_dataframe(df, kind="csv_batch", save=False)
                st.session_state["active_pred"] = (sig, out["predicted_kwh"].to_numpy())
                st.rerun()
            except Exception as exc:
                st.error(f"Erreur pendant la prédiction : {safe_message(exc)}")
        st.stop()
    predictions = cached[1]

try:
    anomalies = av.detect_anomalies(df, method, threshold, predictions)
except Exception as exc:
    st.error(f"Détection impossible : {safe_message(exc)}")
    st.stop()
st.session_state["anomalies"] = (anomalies, av.METHODS[method], ui.dataset_signature(df, label))

s = av.summarize(anomalies, len(df))
ui.kpi_row([("Mesures inhabituelles", fmt_int(s["count"]), f"{s['share_pct']:.2f} % des mesures", "amber"),
            ("Niveau élevé", fmt_int(s["by_level"].get("Élevé", 0)), "", "red"),
            ("Niveau modéré", fmt_int(s["by_level"].get("Modéré", 0)), "", "amber"),
            ("Niveau faible", fmt_int(s["by_level"].get("Faible", 0)), "", "blue"),
            ("Au-dessus de la référence", f"{s['high_share_pct']:.0f} %", "des cas détectés", "blue")])
if anomalies.empty:
    st.success("Aucune consommation inhabituelle avec ces paramètres.")
    st.stop()

fig = go.Figure(go.Scattergl(x=df["timestamp"], y=df["consumption_kwh"], mode="lines", name="Consommation", line=dict(color="#475A7C", width=1)))
tone = {"Faible": ui.BLUE, "Modéré": ui.AMBER, "Élevé": ui.RED}
for lvl, g in anomalies.groupby("level"):
    fig.add_trace(go.Scattergl(x=g["timestamp"], y=g["observed_kwh"], mode="markers", name=f"Niveau {lvl.lower()}",
                               marker=dict(color=tone[lvl], size=8, line=dict(width=1, color="#0B1220"))))
fig.update_yaxes(title="kWh")
ui.show(ui.style_fig(fig, 380, "Consommation et mesures inhabituelles"))

g1, g2 = st.columns(2)
hours = anomalies["hour"].value_counts().sort_index().reset_index()
hours.columns = ["Heure", "Nombre"]
g1.plotly_chart(ui.style_fig(px.bar(hours, x="Heure", y="Nombre", color_discrete_sequence=[ui.AMBER]), 300, "Répartition par heure"), width="stretch")
ctx = anomalies["context"].value_counts().reset_index()
ctx.columns = ["Contexte", "Nombre"]
g2.plotly_chart(ui.style_fig(px.bar(ctx, x="Contexte", y="Nombre", color_discrete_sequence=[ui.BLUE]), 300, "Répartition par type de jour"), width="stretch")

st.subheader("Détail")
table = anomalies.rename(columns={"timestamp": "Date et heure", "observed_kwh": "Valeur observée (kWh)", "reference_kwh": "Référence (kWh)",
                                  "deviation_kwh": "Écart (kWh)", "deviation_pct": "Écart (%)", "score": "Score",
                                  "direction": "Sens", "level": "Niveau d'alerte", "context": "Contexte", "hour": "Heure"}).drop(columns=["method"])
st.dataframe(table.round(2), width="stretch", hide_index=True)
st.download_button("Télécharger les anomalies (CSV)", anomalies.round(3).to_csv(index=False).encode("utf-8"), "anomalies.csv", "text/csv", key="anom_dl")
