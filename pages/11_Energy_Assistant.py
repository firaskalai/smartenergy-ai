import streamlit as st
from database import db_manager
from services import analytics_service as an
from services import anomaly_service as av
from utils import ui
from utils.helpers import fmt_kwh
from utils.validators import TARGET_COL

ui.page_header("Assistant énergétique", "Posez une question sur les données, les tendances et les alertes de SmartEnergy")
ui.synthetic_banner()
active = ui.get_active_dataset()
if active is None:
    st.warning("Aucun jeu de données actif.")
    st.stop()
df, label, _ = active
k = an.kpis(df)
try:
    anomalies = av.detect_anomalies(df)
except Exception:
    anomalies = None

st.markdown("#### Que souhaitez-vous savoir ?")
examples = ["Quelle est ma consommation moyenne ?", "Quand la consommation est-elle la plus élevée ?", "Quel jour consomme le plus ?", "Y a-t-il des anomalies ?", "Résume les données du projet."]
selected = st.selectbox("Questions suggérées", ["Choisir une question…"] + examples)
question = st.text_input("Votre question", value="" if selected == "Choisir une question…" else selected, placeholder="Ex. : Quelle est l'heure de pointe ?")

def answer(q: str) -> str:
    ql = q.lower()
    if any(x in ql for x in ['moyenne','average']):
        return f"La consommation moyenne observée est de **{fmt_kwh(k['mean_kwh'])}** sur **{k['n']:,} mesures**. La consommation totale de la période est de **{fmt_kwh(k['total_kwh'], 0)}**."
    if any(x in ql for x in ['maximum','maximale','pic','pointe','élevée','elevee','heure']):
        by = an.mean_by(df, '_hour')
        row = by.loc[by.mean_kwh.idxmax()]
        return f"L'heure présentant la consommation moyenne la plus élevée est **{int(row['key']):02d}h**, avec **{fmt_kwh(row['mean_kwh'])}** en moyenne. Le maximum observé sur toute la période est **{fmt_kwh(k['max_kwh'])}**."
    if any(x in ql for x in ['jour','semaine','week-end','weekend']):
        by = an.mean_by(df, '_dow')
        from utils.helpers import DAY_NAMES_FR
        row = by.loc[by.mean_kwh.idxmax()]
        return f"Le jour ayant la consommation moyenne la plus élevée est **{DAY_NAMES_FR[int(row['key'])]}**, avec **{fmt_kwh(row['mean_kwh'])}**."
    if 'anomal' in ql or 'alerte' in ql:
        if anomalies is None:
            return "La détection d'anomalies n'a pas pu être exécutée sur ce jeu de données."
        return f"La méthode statistique de détection a identifié **{len(anomalies)} anomalie(s)** sur **{len(df)} mesures** ({len(anomalies)/len(df)*100:.1f} %). Une anomalie statistique signale une valeur inhabituelle ; elle ne prouve pas une panne."
    if any(x in ql for x in ['résum','resume','données','donnees','projet','dataset']):
        return f"Le jeu actif **{label}** contient **{k['n']:,} mesures**. Consommation totale : **{fmt_kwh(k['total_kwh'],0)}** ; moyenne : **{fmt_kwh(k['mean_kwh'])}** ; minimum : **{fmt_kwh(k['min_kwh'])}** ; maximum : **{fmt_kwh(k['max_kwh'])}**."
    if 'prédic' in ql or 'prediction' in ql or 'prévision' in ql or 'prevision' in ql:
        last = db_manager.last_prediction()
        return f"La dernière prédiction enregistrée est **{fmt_kwh(last['predicted_kwh'])}**." if last else "Aucune prédiction n'est encore enregistrée. Lancez d'abord une prévision depuis la page Prévision."
    return "Je peux analyser la consommation moyenne, les pics horaires, les jours les plus consommateurs, les anomalies, les dernières prédictions et résumer le dataset. Essayez une des questions suggérées."

if st.button("Analyser", type="primary", disabled=not question.strip()):
    st.session_state['assistant_last_question'] = question
    st.session_state['assistant_last_answer'] = answer(question)
if st.session_state.get('assistant_last_answer'):
    with st.chat_message('assistant'):
        st.markdown(st.session_state['assistant_last_answer'])
    st.caption("Réponse calculée à partir du dataset actif et de l'historique SmartEnergy. Cet assistant analytique n'utilise pas de service LLM externe.")
with st.expander("Données disponibles pour l'assistant"):
    st.write({"Jeu de données": label, "Mesures": k['n'], "Période début": str(k['start']), "Période fin": str(k['end']), "Modèle": "PipelineModel Spark existant"})
