import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from services import analytics_service as an
from services.prediction_service import evaluate_against_target
from utils import ui
from utils.helpers import DAY_SHORT_FR, MONTH_SHORT_FR, fmt_int, fmt_kwh, safe_message
from utils.validators import FEATURE_COLS, TARGET_COL, ValidationError

ui.page_header("Analyse historique", "Importez votre CSV, contrôlez-le, nettoyez-le et analysez les tendances")
ui.synthetic_banner()

source = st.radio("Source des données", ["Données synthétiques du projet", "Importer mon fichier CSV"], horizontal=True, key="hist_source")
df_raw, label = None, ""
if source.startswith("Importer"):
    up = st.file_uploader("Fichier CSV (colonnes attendues : timestamp ou date(+hour), consumption_kwh, et les 8 variables du modèle pour la prédiction)",
                          type=["csv"], key="hist_upload")
    if up is None:
        st.info("Importez un fichier CSV pour commencer. Taille maximale : 50 Mo.")
        st.stop()
    try:
        df_raw = an.read_csv_any(up)
        label = f"Import utilisateur : {up.name}"
    except Exception as exc:
        st.error(f"Lecture impossible : {safe_message(exc)}")
        st.stop()
else:
    loaded = ui.default_dataset()
    if loaded is None:
        st.stop()
    # on repart du fichier brut pour montrer le contrôle qualité
    from utils.helpers import get_data_path
    df_raw, label = an.read_csv_any(get_data_path()), ui.DEFAULT_LABEL
st.subheader("1. Validation des colonnes et qualité des données")
rep = an.inspect_dataframe(df_raw)
ui.kpi_row([("Lignes", fmt_int(rep["rows"]), f"{len(rep['columns'])} colonnes", "blue"),
            ("Doublons", fmt_int(rep["duplicates"]), "lignes identiques", "amber" if rep["duplicates"] else "green"),
            ("Valeurs manquantes", fmt_int(sum(rep["missing_values"].values())), f"{len(rep['missing_values'])} colonne(s)", "amber" if rep["missing_values"] else "green"),
            ("Valeurs hors plage", fmt_int(sum(rep["out_of_range"].values())), f"{len(rep['out_of_range'])} colonne(s)", "amber" if rep["out_of_range"] else "green")])
if rep["missing_target"]:
    st.error(f"Colonne obligatoire absente : {TARGET_COL}.")
if rep["missing_time"]:
    st.error("Colonne temporelle absente : « timestamp » ou « date » (+ « hour ») est nécessaire.")
if rep["missing_features"]:
    st.warning("Colonnes absentes pour la prédiction Spark : " + ", ".join(rep["missing_features"])
               + ". L'analyse reste possible, mais pas la prédiction.")
if rep["missing_values"]:
    st.write("Valeurs manquantes par colonne :", rep["missing_values"])
if rep["out_of_range"]:
    st.write("Valeurs hors plage par colonne :", rep["out_of_range"])
if rep["non_numeric"]:
    st.write("Valeurs non numériques par colonne :", rep["non_numeric"])
if not rep["ready_for_analytics"]:
    st.stop()
st.subheader("2. Nettoyage")
o1, o2 = st.columns(2)
drop_dup = o1.checkbox("Supprimer les doublons exacts", True, key="hist_dup")
impute = o2.checkbox("Remplacer température / humidité manquantes par la médiane", True, key="hist_imp")
df, crep = an.clean_dataframe(df_raw, drop_dup, impute)
st.write(f"**{fmt_int(crep['rows_before'])} → {fmt_int(crep['rows_after'])} lignes** · doublons supprimés : {crep['duplicates_removed']} · "
         f"valeurs hors plage mises en manquant : {sum(crep['set_missing_out_of_range'].values())} · "
         f"valeurs imputées : {sum(crep['imputed'].values())} · lignes incomplètes supprimées : {crep['dropped_incomplete']}")
if df.empty:
    st.error("Aucune ligne exploitable après nettoyage.")
    st.stop()
b1, b2 = st.columns(2)
if b1.button("Utiliser ce jeu pour Tableau de bord, Anomalies, Recommandations et Rapports", key="hist_activate"):
    ui.set_active_dataset(df, label, crep)
    st.success("Jeu de données actif mis à jour.")
if "active_df" in st.session_state and b2.button("Revenir aux données du projet", key="hist_reset"):
    ui.reset_active_dataset()
    st.rerun()
st.download_button("Télécharger les données nettoyées (CSV)", df.to_csv(index=False).encode("utf-8"), "donnees_nettoyees.csv", "text/csv", key="hist_dl_clean")
st.subheader("3. Statistiques descriptives")
st.dataframe(an.describe(df), width="stretch")

st.subheader("4. Tendances")
k = an.kpis(df)
trend = an.trend_summary(df)
ui.kpi_row([("Période", f"{k['start']:%d/%m/%Y} → {k['end']:%d/%m/%Y}", "", "blue"),
            ("Moyenne", fmt_kwh(k["mean_kwh"]), f"max {k['max_kwh']:.0f} kWh", "blue"),
            ("Tendance linéaire", f"{trend['slope_per_30d']:+.2f} kWh / 30 j" if trend else "—",
             f"R² = {trend['r2']:.3f}" if trend else "période trop courte", "green")])
gran = st.radio("Granularité", ["Jour", "Semaine", "Mois"], horizontal=True, key="hist_gran")
series = an.resample_series(df, {"Jour": "D", "Semaine": "W", "Mois": "MS"}[gran])
fig = go.Figure(go.Scatter(x=series["timestamp"], y=series["mean_kwh"], mode="lines", name="Moyenne (kWh)", line=dict(color=ui.BLUE)))
fig.add_trace(go.Scatter(x=series["timestamp"], y=series["mean_kwh"].rolling(7 if gran == "Jour" else 3, min_periods=1).mean(),
                         mode="lines", name="Moyenne mobile", line=dict(color=ui.GREEN, width=2.5)))
ui.show(ui.style_fig(fig, 360, "Consommation moyenne dans le temps"))
c1, c2 = st.columns(2)
h = an.mean_by(df, "_hour")
c1.plotly_chart(ui.style_fig(px.bar(h, x="key", y="mean_kwh", labels={"key": "Heure", "mean_kwh": "kWh moyen"}, color_discrete_sequence=[ui.BLUE]), 300, "Par heure"), width="stretch")
d = an.mean_by(df, "_dow"); d["jour"] = d["key"].astype(int).map(lambda i: DAY_SHORT_FR[i])
c2.plotly_chart(ui.style_fig(px.bar(d, x="jour", y="mean_kwh", labels={"mean_kwh": "kWh moyen", "jour": ""}, color_discrete_sequence=[ui.GREEN]), 300, "Par jour de la semaine"), width="stretch")
tb = an.temperature_bands(df)
if tb is not None:
    st.plotly_chart(ui.style_fig(px.bar(tb, x="band", y="mean_kwh", labels={"band": "Température", "mean_kwh": "kWh moyen"}, color_discrete_sequence=[ui.AMBER]), 300, "Par tranche de température"), width="stretch")
st.subheader("5. Calcul sur l'ensemble des mesures")
if rep["missing_features"]:
    st.info("Prédiction indisponible : colonnes manquantes (" + ", ".join(rep["missing_features"]) + ").")
else:
    svc = ui.get_service()
    if svc is not None:
        save = st.checkbox("Enregistrer chaque prédiction dans l'historique", value=len(df) <= 2000, key="hist_save",
                           help="Désactivé par défaut au-delà de 2 000 lignes pour garder la base légère.")
        if st.button("Calculer pour toutes les lignes", type="primary", key="hist_predict"):
            try:
                with st.spinner(f"Prédiction de {fmt_int(len(df))} lignes avec Spark…"):
                    st.session_state["hist_pred"] = (svc.predict_dataframe(df, kind="csv_batch", save=save), label)
            except ValidationError as exc:
                for err in exc.errors:
                    st.error(err)
            except Exception as exc:
                st.error(f"Erreur pendant la prédiction : {safe_message(exc)}")
        stored = st.session_state.get("hist_pred")
        if stored is not None and stored[1] == label and len(stored[0]) == len(df):
            pred = stored[0]
            ui.kpi_row([("Lignes prédites", fmt_int(len(pred)), "PipelineModel.transform()", "green")]
                       + ([("RMSE", f"{m['rmse']:.2f} kWh", "réel vs prédit", "blue"), ("MAE", f"{m['mae']:.2f} kWh", "", "blue"),
                           ("R²", f"{m['r2']:.4f}", "", "green")] if (m := evaluate_against_target(pred)) else []))
            if TARGET_COL in pred.columns:
                sample = pred.sample(min(3000, len(pred)), random_state=0)
                f1 = px.scatter(sample, x=TARGET_COL, y="predicted_kwh", opacity=.45, labels={TARGET_COL: "Réel (kWh)", "predicted_kwh": "Prédit (kWh)"}, color_discrete_sequence=[ui.BLUE])
                lim = [float(sample[TARGET_COL].min()), float(sample[TARGET_COL].max())]
                f1.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="y = x", line=dict(color=ui.GREEN, dash="dash")))
                g1, g2 = st.columns(2)
                g1.plotly_chart(ui.style_fig(f1, 340, "Réel vs prédit (échantillon)"), width="stretch")
                tail = pred.tail(24 * 14)
                f2 = go.Figure([go.Scatter(x=tail["timestamp"], y=tail[TARGET_COL], name="Réel", line=dict(color=ui.BLUE)),
                                go.Scatter(x=tail["timestamp"], y=tail["predicted_kwh"], name="Prédit", line=dict(color=ui.GREEN, dash="dot"))])
                g2.plotly_chart(ui.style_fig(f2, 340, "14 derniers jours"), width="stretch")
            st.download_button("Télécharger les prédictions (CSV)", pred.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv", key="hist_dl_pred")
