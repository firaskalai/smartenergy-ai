import streamlit as st

from services import anomaly_service as av
from services import recommendation_service as rs
from utils import ui
from utils.helpers import safe_message

ui.page_header("Recommandations énergétiques", "Conseils établis à partir des données observées et des scénarios calculés")
ui.synthetic_banner()

active = ui.get_active_dataset()
if active is None:
    st.stop()
df, label, _ = active
st.caption(f"Source des données : **{label}**")

with st.expander("Tarif électrique (optionnel)", expanded=False):
    t1, t2 = st.columns(2)
    tariff = t1.number_input("Prix du kWh (0 = non renseigné)", 0.0, 10.0, 0.0, 0.01, format="%.3f", key="rec_tariff")
    currency = t2.text_input("Devise", "", max_chars=6, key="rec_currency", placeholder="ex. TND, EUR")
    st.caption("Sans tarif, aucune économie financière n'est estimée : les écarts sont exprimés en kWh.")

svc = ui.get_service()
simulate = (lambda scen: svc.predict_scenarios(scen, save=False)) if svc else None
if svc is None:
    st.warning("Le modèle Spark est indisponible : les recommandations issues de simulations ne seront pas produites.")

try:
    with st.spinner("Analyse des données et simulations avec le modèle Spark…"):
        anomalies = av.detect_anomalies(df, "zscore_context")
        recs = rs.build_recommendations(df, anomalies, simulate, tariff_per_kwh=tariff or None, currency=currency.strip())
except Exception as exc:
    st.error(f"Impossible de générer les recommandations : {safe_message(exc)}")
    st.stop()
st.session_state["recommendations"] = recs

tone = {"important": "red", "attention": "amber", "info": "blue"}
name = {"important": "Prioritaire", "attention": "À surveiller", "info": "Information"}
st.subheader(f"{len(recs)} recommandation(s)")
for r in recs:
    ui.card(r["title"], r["evidence"], chips=ui.chip(name[r["severity"]], tone[r["severity"]]) + ui.chip(r["source"], "green"))
    st.markdown(f"<div style='margin:-.4rem 0 1rem 1rem;color:#CBD5E1;font-size:.9rem'>➜ <b>Action :</b> {r['action']}</div>", unsafe_allow_html=True)
