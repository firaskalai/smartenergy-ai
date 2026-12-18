import plotly.graph_objects as go
import streamlit as st

from database import db_manager
from services import analytics_service as an
from utils import ui
from utils.helpers import DAY_NAMES_FR, MONTH_NAMES_FR, fmt_kwh, fmt_pct
from utils.validators import FEATURE_COLS, LABELS, ValidationError

ui.page_header("Prévision", "Estimation de la consommation horaire à partir des paramètres sélectionnés")
ui.synthetic_banner()

DEFAULTS = {"pred_hour": 20, "pred_dow": 2, "pred_month": 7, "pred_temp": 30.0, "pred_hum": 55.0,
            "pred_weekend": 0, "pred_holiday": 0, "pred_prev": 450.0}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

svc = ui.get_service()
if svc is None:
    st.stop()


def reuse(row: dict) -> None:
    """Callback : recharge une prédiction précédente dans le formulaire."""
    st.session_state.update({"pred_hour": int(row["hour"]), "pred_dow": int(row["day_of_week"]),
                             "pred_month": int(row["month"]), "pred_temp": float(row["temperature"]),
                             "pred_hum": float(row["humidity"]), "pred_weekend": int(row["is_weekend"]),
                             "pred_holiday": int(row["is_holiday"]), "pred_prev": float(row["previous_consumption"])})


st.subheader("Variables d'entrée")
c1, c2, c3, c4 = st.columns(4)
c1.slider(LABELS["hour"] + " (0-23)", 0, 23, key="pred_hour")
c2.selectbox(LABELS["day_of_week"], range(7), format_func=lambda i: f"{i} — {DAY_NAMES_FR[i]}", key="pred_dow")
c3.selectbox(LABELS["month"], range(1, 13), format_func=lambda i: f"{i} — {MONTH_NAMES_FR[i - 1]}", key="pred_month")
c4.number_input(LABELS["temperature"], -30.0, 55.0, step=0.5, key="pred_temp")
c5, c6, c7, c8 = st.columns(4)
c5.number_input(LABELS["humidity"], 0.0, 100.0, step=1.0, key="pred_hum")
c6.radio(LABELS["is_weekend"], [0, 1], format_func=lambda v: "Oui (1)" if v else "Non (0)", horizontal=True, key="pred_weekend")
c7.radio(LABELS["is_holiday"], [0, 1], format_func=lambda v: "Oui (1)" if v else "Non (0)", horizontal=True, key="pred_holiday")
c8.number_input(LABELS["previous_consumption"], 0.0, 100000.0, step=5.0, key="pred_prev")

values = {"hour": st.session_state["pred_hour"], "day_of_week": st.session_state["pred_dow"],
          "month": st.session_state["pred_month"], "temperature": st.session_state["pred_temp"],
          "humidity": st.session_state["pred_hum"], "is_weekend": st.session_state["pred_weekend"],
          "is_holiday": st.session_state["pred_holiday"], "previous_consumption": st.session_state["pred_prev"]}

# avertissements non bloquants : cohérence et hors plage d'entraînement connue (données du projet)
from utils.validators import consistency_warnings  # noqa: E402

for w in consistency_warnings(values):
    st.warning(w)
loaded = ui.default_dataset()
if loaded is not None:
    ref = loaded[0]
    for col in ("temperature", "humidity", "previous_consumption"):
        lo, hi = float(ref[col].min()), float(ref[col].max())
        if not lo <= values[col] <= hi:
            st.info(f"{LABELS[col]} = {values[col]:g} est hors de la plage observée dans les données du projet "
                    f"[{lo:.1f} ; {hi:.1f}] : le modèle extrapole, le résultat est moins fiable.")

if st.button("Calculer la prévision", type="primary", key="gen_pred"):
    try:
        with st.spinner("Calcul de la prédiction avec Spark…"):
            st.session_state["last_result"] = svc.predict_single(values, kind="manual")
    except ValidationError as exc:
        st.session_state.pop("last_result", None)
        for err in exc.errors:
            st.error(err)
    except Exception as exc:
        st.session_state.pop("last_result", None)
        from utils.helpers import safe_message
        st.error(f"Erreur pendant la prédiction : {safe_message(exc)}")

res = st.session_state.get("last_result")
if res:
    st.subheader("Résultat")
    arrow = {"hausse": "▲", "baisse": "▼", "stable": "■", "indéterminé": "—"}[res["direction"]]
    tone = {"hausse": "red", "baisse": "green", "stable": "blue", "indéterminé": "blue"}[res["direction"]]
    ui.kpi_row([
        ("Consommation prédite", fmt_kwh(res["predicted_kwh"]), f"ID {res['prediction_id']}", "green"),
        ("Consommation précédente", fmt_kwh(res["previous_kwh"]), "valeur saisie", "blue"),
        ("Variation", f"{arrow} {fmt_pct(res['variation_pct'])}", f"{res['direction']} par rapport à la précédente", tone),
    ])
    fig = go.Figure(go.Bar(x=["Précédente", "Prédite"], y=[res["previous_kwh"], res["predicted_kwh"]],
                           marker_color=[ui.BLUE, ui.GREEN], text=[f"{res['previous_kwh']:.1f}", f"{res['predicted_kwh']:.1f}"],
                           textposition="outside"))
    fig.update_yaxes(title="kWh", rangemode="tozero")
    ui.show(ui.style_fig(fig, 320, "Précédente vs prédite"))
    st.caption("Résultat calculé à partir du modèle chargé et ajouté à l'historique.")
st.subheader("Historique des prédictions")
hist = db_manager.list_predictions(limit=100)
if hist.empty:
    st.info("Aucune prédiction enregistrée pour l'instant.")
else:
    total = db_manager.count_predictions()
    st.caption(f"{total} prédiction(s) enregistrée(s) ; les 100 plus récentes sont affichées.")
    shown = hist.rename(columns={"prediction_id": "ID", "created_at": "Date (UTC)", "kind": "Type", "predicted_kwh": "Prédit (kWh)"})
    shown["Type"] = shown["Type"].map(lambda k: db_manager.KINDS.get(k, k))
    st.dataframe(shown.drop(columns=["batch_id", "model_info"]), width="stretch", hide_index=True)
    ids = hist[hist["kind"] == "manual"]["prediction_id"].tolist() or hist["prediction_id"].tolist()
    cc1, cc2 = st.columns([2, 1])
    chosen = cc1.selectbox("Réutiliser une prédiction précédente", ids[:50], key="reuse_id")
    row = hist[hist["prediction_id"] == chosen].iloc[0].to_dict()
    cc2.write("")
    cc2.button("Charger dans le formulaire", on_click=reuse, args=(row,), key="reuse_btn")
    full = db_manager.export_history()
    st.download_button("Télécharger l'historique complet (CSV)", full.to_csv(index=False).encode("utf-8"),
                       "historique_predictions.csv", "text/csv", key="dl_hist")
