import plotly.graph_objects as go
import streamlit as st
from services.forecast_service import forecast_hours
from utils import ui
from utils.helpers import fmt_kwh

ui.page_header("Prévision 24 h / 7 jours", "Projection horaire récursive avec le modèle Spark sauvegardé")
ui.synthetic_banner()
active = ui.get_active_dataset()
if active is None:
    st.warning("Aucun jeu de données actif.")
    st.stop()
history, label, _ = active
svc = ui.get_service()
if svc is None:
    st.stop()

c1, c2, c3, c4 = st.columns(4)
horizon_label = c1.radio("Horizon", ["24 heures", "7 jours"], horizontal=True)
horizon = 24 if horizon_label == "24 heures" else 168
def_temp = float(history['temperature'].dropna().iloc[-1]) if 'temperature' in history and history['temperature'].notna().any() else 20.0
def_hum = float(history['humidity'].dropna().iloc[-1]) if 'humidity' in history and history['humidity'].notna().any() else 50.0
temp = c2.number_input("Température supposée (°C)", -30.0, 55.0, def_temp, 0.5)
hum = c3.number_input("Humidité supposée (%)", 0.0, 100.0, def_hum, 1.0)
holiday = c4.selectbox("Jour férié", [0, 1], format_func=lambda x: "Non" if x == 0 else "Oui")
st.caption(f"Source : {label}. Les variables météo sont maintenues constantes selon les hypothèses choisies ; les jours fériés sont paramétrables.")
if st.button("Générer la prévision", type="primary"):
    with st.spinner("Calcul des prévisions par le modèle Spark…"):
        try:
            st.session_state['horizon_forecast'] = forecast_hours(svc, history, horizon, temp, hum, holiday)
            st.session_state['horizon_forecast_assumptions'] = (temp, hum, holiday, horizon)
        except Exception as exc:
            st.error(f"La prévision n'a pas pu être calculée : {exc}")

forecast = st.session_state.get('horizon_forecast')
if forecast is not None:
    total = float(forecast.predicted_kwh.sum())
    avg = float(forecast.predicted_kwh.mean())
    peak = forecast.loc[forecast.predicted_kwh.idxmax()]
    ui.kpi_row([("Énergie projetée", fmt_kwh(total), horizon_label, "green"),
                ("Moyenne horaire", fmt_kwh(avg), "sur l'horizon", "blue"),
                ("Pic prévu", fmt_kwh(peak.predicted_kwh), peak.timestamp.strftime('%d/%m à %Hh'), "amber")])
    fig = go.Figure(go.Scatter(x=forecast.timestamp, y=forecast.predicted_kwh, mode='lines',
        line=dict(color=ui.BLUE, width=3, shape='spline'), fill='tozeroy', fillcolor='rgba(16,168,117,.12)', name='Prévision Spark'))
    fig.update_yaxes(title='Consommation prévue (kWh)')
    ui.show(ui.style_fig(fig, 420, 'Consommation énergétique prévue'))
    st.dataframe(forecast[['timestamp','predicted_kwh']].rename(columns={'timestamp':'Date / heure','predicted_kwh':'Prévision (kWh)'}), use_container_width=True, hide_index=True)
    st.download_button('Exporter la prévision CSV', forecast.to_csv(index=False).encode('utf-8'), 'smartenergy_forecast.csv', 'text/csv')
    t, h, hol, _ = st.session_state.get('horizon_forecast_assumptions', (temp, hum, holiday, horizon))
    st.info(f"Hypothèses utilisées : température {t:.1f} °C, humidité {h:.1f} %, jour férié : {'oui' if hol else 'non'}. Prévision simulée à partir de données synthétiques, pas d'une mesure de compteur en direct.")
else:
    st.info("Choisissez l'horizon et les hypothèses, puis cliquez sur « Générer la prévision ».")
