"""Informations sur le projet, le modèle et les données."""
import streamlit as st

from utils import ui
from utils.helpers import SYNTHETIC_NOTICE
from utils.validators import FEATURE_COLS, TARGET_COL

ui.page_header("À propos", "Présentation de l'application et des données")
st.warning(SYNTHETIC_NOTICE)

st.markdown(
    f"""
### Modèle de calcul

Le modèle de régression a été entraîné avec **Apache Spark MLlib** puis sauvegardé
au format `PipelineModel`. L'application charge ce modèle pour produire les prévisions ;
aucun nouvel entraînement n'est effectué au démarrage.

### Variables utilisées

**Entrées :** `{", ".join(FEATURE_COLS)}`

**Variable estimée :** `{TARGET_COL}`

### Fonctionnalités

- Tableau de bord et indicateurs de consommation
- Prévision à partir des paramètres saisis
- Comparaison de scénarios
- Analyse de fichiers historiques
- Détection statistique des valeurs inhabituelles
- Recommandations et export PDF

### Périmètre et limites

Le jeu de données fourni est synthétique. Les résultats illustrent le fonctionnement
de la méthode sur ces données et ne représentent pas des mesures issues d'un compteur réel.
Les anomalies signalent des écarts statistiques ; elles ne constituent pas un diagnostic technique.
"""
)
