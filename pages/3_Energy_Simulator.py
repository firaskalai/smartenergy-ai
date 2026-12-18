import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import ui
from utils.helpers import DAY_NAMES_FR, MONTH_NAMES_FR, fmt_kwh, safe_message
from utils.validators import FEATURE_COLS, LABELS, ValidationError, consistency_warnings

ui.page_header("Simulateur d'énergie", "Comparez plusieurs scénarios à paramètres contrôlés")
ui.synthetic_banner()

svc = ui.get_service()
if svc is None:
    st.stop()

PRESETS = ["Température : 18 °C vs 30 °C", "Semaine vs week-end", "Heures de la journée (3 h, 8 h, 14 h, 20 h)",
           "Humidité : 30 % / 60 % / 90 %", "Personnalisé"]

st.subheader("1. Scénario de base")
b1, b2, b3, b4 = st.columns(4)
base = {
    "hour": b1.slider("Heure", 0, 23, 20, key="sim_hour"),
    "day_of_week": b2.selectbox("Jour", range(7), index=2, format_func=lambda i: f"{i} — {DAY_NAMES_FR[i]}", key="sim_dow"),
    "month": b3.selectbox("Mois", range(1, 13), index=6, format_func=lambda i: f"{i} — {MONTH_NAMES_FR[i - 1]}", key="sim_month"),
    "temperature": b4.number_input("Température (°C)", -30.0, 55.0, 24.0, 0.5, key="sim_temp"),
}
b5, b6, b7, b8 = st.columns(4)
base.update({
    "humidity": b5.number_input("Humidité (%)", 0.0, 100.0, 55.0, 1.0, key="sim_hum"),
    "is_weekend": b6.radio("Week-end", [0, 1], horizontal=True, format_func=lambda v: "Oui" if v else "Non", key="sim_we"),
    "is_holiday": b7.radio("Jour férié", [0, 1], horizontal=True, format_func=lambda v: "Oui" if v else "Non", key="sim_hol"),
    "previous_consumption": b8.number_input("Consommation précédente (kWh)", 0.0, 100000.0, 450.0, 5.0, key="sim_prev"),
})
st.caption("La consommation précédente reste identique dans tous les scénarios : seules les variables modifiées changent.")


def build_preset(name: str) -> list[dict]:
    def s(label, **chg):
        return {"scénario": label, **{**base, **chg}}
    if name.startswith("Température"):
        return [s("18 °C", temperature=18.0), s("30 °C", temperature=30.0)]
    if name.startswith("Semaine"):
        return [s("Semaine (mercredi)", day_of_week=2, is_weekend=0), s("Week-end (samedi)", day_of_week=5, is_weekend=1)]
    if name.startswith("Heures"):
        return [s(f"{h:02d} h", hour=h) for h in (3, 8, 14, 20)]
    if name.startswith("Humidité"):
        return [s(f"{h} %", humidity=float(h)) for h in (30, 60, 90)]
    return [s("Scénario A"), s("Scénario B", temperature=base["temperature"] + 5)]


st.subheader("2. Scénarios à comparer")
preset = st.selectbox("Préréglage", PRESETS, key="sim_preset")
if st.session_state.get("sim_preset_applied") != (preset, tuple(sorted(base.items()))):
    st.session_state["sim_table"] = pd.DataFrame(build_preset(preset))
    st.session_state["sim_preset_applied"] = (preset, tuple(sorted(base.items())))
    st.session_state["sim_ver"] = st.session_state.get("sim_ver", 0) + 1   # réinitialise l'éditeur
st.caption("Le premier scénario sert de référence. Vous pouvez modifier les valeurs ou ajouter des lignes (max. 8).")
edited = st.data_editor(
    st.session_state["sim_table"], num_rows="dynamic", width="stretch", hide_index=True, key=f"sim_editor_{st.session_state.get('sim_ver', 0)}",
    column_config={
        "scénario": st.column_config.TextColumn("Scénario", required=True),
        "hour": st.column_config.NumberColumn("hour", min_value=0, max_value=23, step=1),
        "day_of_week": st.column_config.NumberColumn("day_of_week", min_value=0, max_value=6, step=1),
        "month": st.column_config.NumberColumn("month", min_value=1, max_value=12, step=1),
        "temperature": st.column_config.NumberColumn("temperature", min_value=-30.0, max_value=55.0, step=0.5),
        "humidity": st.column_config.NumberColumn("humidity", min_value=0.0, max_value=100.0, step=1.0),
        "is_weekend": st.column_config.NumberColumn("is_weekend", min_value=0, max_value=1, step=1),
        "is_holiday": st.column_config.NumberColumn("is_holiday", min_value=0, max_value=1, step=1),
        "previous_consumption": st.column_config.NumberColumn("previous_consumption", min_value=0.0, step=5.0),
    })
save = st.checkbox("Enregistrer les scénarios dans l'historique", value=True, key="sim_save")

if st.button("Lancer la simulation avec le modèle Spark", type="primary", key="sim_run"):
    try:
        rows = edited.dropna(how="all")
        if len(rows) > 8:
            raise ValidationError("Maximum 8 scénarios.")
        scenarios = []
        for _, r in rows.iterrows():
            scenarios.append({"name": str(r.get("scénario") or "Scénario"), **{c: r[c] for c in FEATURE_COLS}})
        for sc in scenarios:
            for w in consistency_warnings({k: sc[k] for k in FEATURE_COLS}):
                st.warning(f"{sc['name']} : {w}")
        with st.spinner("Envoi des scénarios au modèle Spark…"):
            st.session_state["sim_result"] = svc.predict_scenarios(scenarios, save=save)
    except ValidationError as exc:
        st.session_state.pop("sim_result", None)
        for err in exc.errors:
            st.error(err)
    except Exception as exc:
        st.session_state.pop("sim_result", None)
        st.error(f"Erreur pendant la simulation : {safe_message(exc)}")

res = st.session_state.get("sim_result")
if res is not None:
    st.subheader("3. Résultats")
    ref = res.iloc[0]
    out = res[["scenario", "predicted_kwh", "delta_kwh", "delta_pct"]].rename(columns={
        "scenario": "Scénario", "predicted_kwh": "Prédiction (kWh)", "delta_kwh": "Écart vs référence (kWh)",
        "delta_pct": "Variation (%)"}).round(2)
    st.dataframe(out, width="stretch", hide_index=True)
    colors = [ui.BLUE] + [ui.RED if d > 0 else ui.GREEN for d in res["delta_kwh"].iloc[1:]]
    fig = go.Figure(go.Bar(x=res["scenario"], y=res["predicted_kwh"], marker_color=colors,
                           text=[f"{v:.1f}" for v in res["predicted_kwh"]], textposition="outside"))
    fig.update_yaxes(title="kWh prédits", rangemode="tozero")
    ui.show(ui.style_fig(fig, 360, f"Prédictions par scénario (référence : {ref['scenario']})"))
    best = res.iloc[1:].sort_values("delta_kwh")
    if not best.empty:
        low = best.iloc[0]
        st.success(f"Scénario le moins consommateur parmi les alternatives : **{low['scenario']}** "
                   f"({low['delta_kwh']:+.1f} kWh, {low['delta_pct']:+.1f} % par rapport à « {ref['scenario']} »).")
    st.caption("Toutes les valeurs proviennent de PipelineModel.transform() ; aucune n'est calculée artificiellement.")
    st.download_button("Télécharger les résultats (CSV)", res.to_csv(index=False).encode("utf-8"),
                       "simulation_scenarios.csv", "text/csv", key="sim_dl")
