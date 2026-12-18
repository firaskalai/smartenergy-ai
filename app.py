"""SmartEnergy — application Streamlit."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(
    page_title="SmartEnergy",
    page_icon=str(ROOT / "assets" / "favicon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

from utils.ui import inject_css

st.logo(str(ROOT / "assets" / "logo.png"), size="large")

pages = {
    "Vue d'ensemble": [
        st.Page("pages/1_Dashboard.py", title="Tableau de bord", icon=":material/dashboard:", default=True),
        st.Page("pages/4_Historical_Analytics.py", title="Analyse historique", icon=":material/query_stats:"),
        st.Page("pages/10_Consumption_Heatmap.py", title="Heatmap de consommation", icon=":material/grid_on:"),
    ],
    "Intelligence": [
        st.Page("pages/2_AI_Prediction.py", title="Prévision", icon=":material/bolt:"),
        st.Page("pages/9_Forecast_Horizon.py", title="Prévision 24 h / 7 jours", icon=":material/monitoring:"),
        st.Page("pages/11_Energy_Assistant.py", title="Assistant énergétique", icon=":material/assistant:"),
        st.Page("pages/3_Energy_Simulator.py", title="Simulateur d'énergie", icon=":material/tune:"),
        st.Page("pages/5_Anomaly_Detection.py", title="Détection d'anomalies", icon=":material/crisis_alert:"),
        st.Page("pages/6_Recommendations.py", title="Recommandations", icon=":material/eco:"),
    ],
    "Documents": [
        st.Page("pages/7_Reports.py", title="Rapports PDF", icon=":material/picture_as_pdf:"),
        st.Page("pages/8_About.py", title="À propos", icon=":material/info:"),
    ],
}

navigation = st.navigation(pages)

st.session_state.setdefault("se_dark_mode", False)
dark_mode = st.sidebar.toggle("Mode sombre", key="se_dark_mode")
inject_css(dark=dark_mode)

st.sidebar.markdown(
    """
    <div class="sidebar-footer">
      <strong>SmartEnergy</strong>
      <span>Suivi et analyse de la consommation électrique</span>
    </div>
    """,
    unsafe_allow_html=True,
)

from utils.ui import topbar

topbar(navigation.title)
navigation.run()
