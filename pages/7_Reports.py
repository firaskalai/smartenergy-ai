import streamlit as st

from database import db_manager
from services import anomaly_service as av
from services import recommendation_service as rs
from services.prediction_service import evaluate_against_target
from services.report_service import build_report
from utils import ui
from utils.helpers import safe_message

ui.page_header("Rapports PDF", "Générez et téléchargez un rapport d'analyse complet")
ui.synthetic_banner()

active = ui.get_active_dataset()
if active is None:
    st.stop()
df, label, _ = active
st.caption(f"Source des données : **{label}**")

st.subheader("Contenu du rapport")
c1, c2, c3 = st.columns(3)
inc_sum = c1.checkbox("Résumé des consommations", True, key="rp_sum")
inc_stats = c1.checkbox("Statistiques descriptives", True, key="rp_stats")
inc_charts = c2.checkbox("Graphiques", True, key="rp_charts")
inc_pred = c2.checkbox("Résultats de prédiction (historique du modèle)", True, key="rp_pred")
inc_anom = c3.checkbox("Anomalies détectées", True, key="rp_anom")
inc_rec = c3.checkbox("Recommandations", True, key="rp_rec")

if st.button("Générer le rapport PDF", type="primary", key="rp_build"):
    try:
        with st.spinner("Génération du rapport…"):
            svc = ui.get_service() if (inc_rec or inc_pred) else None
            anomalies, method_label = None, ""
            if inc_anom or inc_rec:
                anomalies = av.detect_anomalies(df, "zscore_context")
                method_label = av.METHODS["zscore_context"]
            recs = None
            if inc_rec:
                sim = (lambda s: svc.predict_scenarios(s, save=False)) if svc else None
                recs = rs.build_recommendations(df, anomalies, sim)
            history = db_manager.list_predictions(limit=50) if inc_pred else None
            metrics = None
            cached = st.session_state.get("hist_pred")
            if inc_pred and cached is not None and "predicted_kwh" in cached[0].columns:
                metrics = evaluate_against_target(cached[0])
            pdf = build_report(df, label, include_summary=inc_sum, include_stats=inc_stats, include_charts=inc_charts,
                               prediction_metrics=metrics, history=history,
                               anomalies=anomalies if inc_anom else None, anomaly_method=method_label,
                               recommendations=recs, model_label=svc.bundle.version_label if svc else "")
        st.session_state["report_pdf"] = pdf
        st.success(f"Rapport généré ({len(pdf) / 1024:.0f} Ko).")
    except Exception as exc:
        st.error(f"Génération impossible : {safe_message(exc)}")

if "report_pdf" in st.session_state:
    st.download_button("Télécharger le rapport (PDF)", st.session_state["report_pdf"], "rapport_smartenergy_ai.pdf",
                       "application/pdf", key="rp_dl")
