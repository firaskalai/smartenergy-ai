import pandas as pd
import plotly.express as px
import streamlit as st
from services import analytics_service as an
from utils import ui
from utils.helpers import DAY_NAMES_FR
from utils.validators import TARGET_COL

ui.page_header("Heatmap de consommation", "Repérez les heures et les jours où la consommation est la plus élevée")
ui.synthetic_banner()
active = ui.get_active_dataset()
if active is None:
    st.warning("Aucun jeu de données actif.")
    st.stop()
df, label, _ = active
w = an.with_calendar(df)
if w['_hour'].isna().all() or w['_dow'].isna().all():
    st.error("Les informations d'heure et de jour sont nécessaires pour construire la heatmap.")
    st.stop()
metric = st.radio("Indicateur", ["Consommation moyenne (kWh)", "Consommation totale (kWh)", "Nombre de mesures"], horizontal=True)
agg = {'Consommation moyenne (kWh)':'mean', 'Consommation totale (kWh)':'sum', 'Nombre de mesures':'count'}[metric]
pivot = w.pivot_table(index='_dow', columns='_hour', values=TARGET_COL, aggfunc=agg, observed=False)
pivot = pivot.reindex(index=range(7), columns=range(24))
pivot.index = [DAY_NAMES_FR[int(i)] for i in pivot.index]
pivot.columns = [f'{int(i):02d}h' for i in pivot.columns]
fig = px.imshow(pivot, aspect='auto', color_continuous_scale=['#EAF8F1','#8BD3B0','#10A875','#14532D'],
                labels=dict(x='Heure de la journée', y='Jour de la semaine', color=metric))
fig.update_layout(height=470, coloraxis_colorbar=dict(title=metric))
ui.show(ui.style_fig(fig, 490, 'Carte thermique — consommation par jour et par heure'))
col1, col2, col3 = st.columns(3)
by_hour = w.groupby('_hour')[TARGET_COL].mean()
by_day = w.groupby('_dow')[TARGET_COL].mean()
col1.metric('Heure la plus consommatrice', f'{int(by_hour.idxmax()):02d}h')
col2.metric('Jour le plus consommateur', DAY_NAMES_FR[int(by_day.idxmax())])
col3.metric('Moyenne générale', f"{w[TARGET_COL].mean():.2f} kWh")
st.caption(f"Source : {label} · Agrégation : {agg}. Les cellules vides correspondent à des périodes sans mesure.")
with st.expander('Voir les données agrégées'):
    st.dataframe(pivot, use_container_width=True)
