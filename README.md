# ⚡🌿 SmartEnergy AI

Application Streamlit locale de prédiction et d'analyse de la consommation électrique, adossée au **PipelineModel Apache Spark MLlib** entraîné dans Google Colab (projet « Prédiction de la consommation d'électricité avec Spark »).

> ⚠️ **Données synthétiques.** Le jeu de données d'origine (`data/electricity_consumption.csv`) est généré par simulation dans le notebook d'entraînement. Aucun résultat affiché ne provient de compteurs électriques réels ou connectés.

## Principe de fidélité au modèle

- Le modèle est chargé **uniquement** avec `PipelineModel.load("model/electricity_model")`.
- L'application **n'entraîne aucun modèle**, n'utilise pas scikit-learn, ne reconstruit pas de `VectorAssembler`, ne code aucune prédiction en dur.
- Variables d'entrée (ordre exact, vérifié dans les métadonnées du modèle à chaque démarrage) :
  `["hour", "day_of_week", "month", "temperature", "humidity", "is_weekend", "is_holiday", "previous_consumption"]` — cible : `consumption_kwh`.
- Si le modèle est absent ou incompatible, l'application affiche une **erreur explicite** et ne produit aucune prédiction.

## Fonctionnalités

| Page | Contenu |
|---|---|
| Tableau de bord | Statut du moteur (Model loaded, Model version, Spark version, Prediction engine), KPI, filtres temporels, 5 graphiques interactifs |
| Prédiction IA | Formulaire des 8 variables, bouton **Generate Prediction**, variation et sens (hausse/baisse), historique réutilisable et exportable |
| Simulateur d'énergie | Scénarios (18 °C vs 30 °C, semaine vs week-end, heures, humidité, personnalisé) envoyés un à un au vrai modèle |
| Analyse historique | Import CSV, validation des colonnes, valeurs manquantes, nettoyage, statistiques, tendances, prédiction Spark sur toutes les lignes, comparaison réel/prédit, exports |
| Détection d'anomalies | IQR / Z-score (global ou contextuel heure × type de jour) et résidu du modèle ; niveaux d'alerte ; écarts statistiques, **pas** des pannes certaines |
| Recommandations | Règles justifiées par des données observées ou des simulations du modèle ; aucune économie financière sans tarif saisi |
| Rapports PDF | Résumé, statistiques, graphiques, prédictions, anomalies, recommandations |

Chaque prédiction est enregistrée dans SQLite (`data/smartenergy.db`) avec : identifiant, date et heure (UTC), type (manuelle / simulation / CSV), les 8 variables et la valeur prédite.

## Installation

### 1. Java (JDK 17 ou 21 obligatoire pour Spark 4)

- **Windows** : installez [Eclipse Temurin 17](https://adoptium.net) (case « Set JAVA_HOME variable » cochée), puis ouvrez un nouveau terminal. Vérification : `java -version`.
  Manuellement : `setx JAVA_HOME "C:\Program Files\Eclipse Adoptium\jdk-17.x.x-hotspot"`.
- **macOS** : `brew install openjdk@17` puis `export JAVA_HOME=$(/usr/libexec/java_home -v 17)`.
- **Linux (Debian/Ubuntu)** : `sudo apt install openjdk-17-jdk-headless` puis `export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64`.

`spark_service.py` configure `JAVA_HOME` automatiquement s'il est absent mais que `java` est dans le `PATH`, et vérifie que la version est ≥ 17.

> **Windows :** certains accès fichiers Hadoop peuvent échouer avec `NativeIO$Windows.access0` si les bibliothèques natives Windows ne sont pas installées. Dans ce cas, `winutils.exe` et `hadoop.dll` doivent être présents dans `%HADOOP_HOME%\\bin` et correspondre à la version Hadoop embarquée dans les JARs PySpark. L'application vérifie leur présence avant de démarrer la JVM et affiche une erreur explicite. Voir « Correction Windows NativeIO » ci-dessous. L'alternative la plus simple est d'exécuter le projet dans WSL2/Ubuntu.

### Correction Windows NativeIO (`UnsatisfiedLinkError`)

Si vous obtenez `java.lang.UnsatisfiedLinkError: ... NativeIO$Windows.access0`, le problème se produit dans la couche native Hadoop Windows, au moment où Spark lit des fichiers. Ce n'est pas une erreur de prédiction et le modèle n'est pas réentraîné.

1. Vérifiez la version Hadoop attendue par votre installation PySpark :

```powershell
python -c "import pyspark, pathlib; p=pathlib.Path(pyspark.__file__).parent/'jars'; print([x.name for x in p.glob('hadoop-client-api-*.jar')])"
```

2. Obtenez les binaires Windows Hadoop (`winutils.exe` et `hadoop.dll`) depuis une source de confiance et compatibles avec cette version exacte. Ne mélangez pas des fichiers provenant de versions Hadoop différentes et ne téléchargez pas de DLL depuis un site non vérifié.
3. Placez les deux fichiers dans un même dossier, par exemple :

```text
C:\\hadoop
└── bin
    ├── winutils.exe
    └── hadoop.dll
```

4. Dans PowerShell, définissez les variables pour le terminal courant (adaptez le chemin) :

```powershell
$env:HADOOP_HOME = "C:\\hadoop"
$env:PATH = "$env:HADOOP_HOME\\bin;$env:PATH"
Test-Path "$env:HADOOP_HOME\\bin\\winutils.exe"
Test-Path "$env:HADOOP_HOME\\bin\\hadoop.dll"
```

Les deux commandes `Test-Path` doivent afficher `True`. Lancez ensuite Streamlit depuis ce même terminal :

```powershell
streamlit run app.py
```

Pour rendre les variables persistantes pour les nouveaux terminaux, configurez `HADOOP_HOME` dans les variables d'environnement Windows et ajoutez `%HADOOP_HOME%\\bin` à `Path`, puis ouvrez un nouveau terminal. Ne modifiez pas `JAVA_HOME` tant que `java -version` et `where.exe java` pointent vers une installation JDK 17 cohérente.

**Important :** le projet ne contient volontairement pas de DLL ou d'exécutable Hadoop tiers. L'application refuse désormais de démarrer Spark sous Windows si ces fichiers sont absents, au lieu de laisser apparaître une longue erreur native ambiguë. Sous Linux/WSL2, ce contrôle Windows est ignoré.

### 2. Python (3.10 à 3.13)

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate        macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt
```

`pyspark==4.0.5` est la version de Spark de votre notebook Colab. **Elle doit correspondre à celle qui a sauvegardé le modèle** : si votre Colab affichait une autre version (`import pyspark; print(pyspark.__version__)`), modifiez cette ligne. L'application compare la version enregistrée dans les métadonnées du modèle à celle installée et refuse de charger un modèle incompatible (version majeure différente ou PySpark plus ancien).

### 3. Emplacement du modèle

Dans Colab, à la fin du notebook :

```python
import pyspark; print("PySpark :", pyspark.__version__)
!cd /content && zip -r electricity_model.zip electricity_model
from google.colab import files
files.download("/content/electricity_model.zip")
```

Décompressez pour obtenir exactement :

```
SmartEnergy-AI/model/electricity_model/
├── metadata/
└── stages/
```

Le chemin est configurable : `SMARTENERGY_MODEL_PATH=/autre/chemin/electricity_model` (autres variables : `SMARTENERGY_DATA_PATH`, `SMARTENERGY_DB_PATH`, `JAVA_HOME`).

### 4. Lancement

```bash
streamlit run app.py
```

Le premier démarrage prend 15 à 30 s (JVM Spark + chargement du modèle) ; ensuite la `SparkSession` et le modèle restent en mémoire (`st.cache_resource`) et sont réutilisés pour toutes les prédictions.

## Vérifications au démarrage (affichées dans le tableau de bord)

1. existence du dossier du modèle ; 2. présence de `metadata/` et `stages/` ; 3. compatibilité de la version Spark ;
4. Java ≥ 17 ; 5. `PipelineModel.load` ; 6. **prédiction réelle** sur une ligne de test ; en plus : le premier étage est un `VectorAssembler` dont `inputCols` est exactement la liste ci-dessus.

## Tests

```bash
pytest -q
```

| Exigence | Fichier |
|---|---|
| 1. Chargement du modèle original | `tests/test_model_loading.py` |
| 2-3. Prédiction sur une ligne / plusieurs lignes | `tests/test_prediction_service.py` |
| 4. Validation des entrées | `tests/test_validators.py` |
| 5. Sauvegarde de l'historique | `tests/test_prediction_service.py`, `tests/test_history_and_analytics.py` |
| 6. Fonctionnement complet de l'application Streamlit | `tests/test_streamlit_app.py` (AppTest sur chaque page + démarrage réel du serveur) |

Les tests Spark utilisent `model/electricity_model` ; s'ils ne le trouvent pas, ils sont ignorés avec un message explicite. L'historique de test utilise une base SQLite temporaire.

## Architecture

```
SmartEnergy-AI/
├── app.py                      point d'entrée (navigation, thème, CSS)
├── pages/                      1_Dashboard … 7_Reports, 8_About (interface uniquement)
├── services/                   logique métier, sans Streamlit
│   ├── spark_service.py        Java, SparkSession unique, inspection/chargement/prédiction
│   ├── prediction_service.py   validation, prédictions, scénarios, historique
│   ├── analytics_service.py    import CSV, nettoyage, agrégations, tendances
│   ├── anomaly_service.py      IQR / Z-score / résidu du modèle
│   ├── recommendation_service.py
│   └── report_service.py       PDF (reportlab + matplotlib)
├── database/db_manager.py      SQLite (requêtes paramétrées)
├── utils/                      validators.py, helpers.py, ui.py
├── model/electricity_model/    ← votre PipelineModel
├── data/electricity_consumption.csv   données synthétiques
├── assets/                     logo (éclair + feuille), CSS
└── tests/
```

## Données et nettoyage

`data/electricity_consumption.csv` est le fichier brut du notebook (17 569 lignes, dont 25 doublons et des valeurs manquantes/aberrantes injectées volontairement). L'application applique les mêmes règles que le notebook : doublons supprimés, températures/humidités hors plage mises en manquant puis remplacées par la médiane → **17 544 lignes**. Vous pouvez remplacer ce fichier par le vôtre (`/content/electricity_consumption.csv` dans Colab) ou importer un autre CSV dans « Analyse historique » (colonnes : `timestamp` ou `date`+`hour`, `consumption_kwh`, et les 8 variables pour la prédiction).

## Sécurité

Entrées validées (types, plages, valeurs manquantes) avant tout appel Spark ; aucune exécution de code utilisateur ; requêtes SQL paramétrées ; fichiers importés limités à 50 Mo ; chemins internes retirés des messages d'erreur affichés.


## Dépannage

| Message | Cause probable |
|---|---|
| « Java est introuvable » / « Java 11 détecté » | Installer JDK 17/21, vérifier `JAVA_HOME` |
| « Modèle introuvable » | Dossier `model/electricity_model` absent ou mal placé |
| « Structure du modèle invalide » | Il manque `metadata/` ou `stages/` (mauvais niveau de dossier après décompression) |
| « Version majeure de Spark incompatible » | Installer `pyspark==<version de Colab>` |
| « Variables du modèle différentes » | Le modèle n'a pas été entraîné avec les 8 variables dans l'ordre attendu |

## Limites

Les résultats reflètent la structure du jeu de données synthétique. Le modèle s'appuie fortement sur `previous_consumption` : dans le simulateur, cette valeur est maintenue fixe, donc l'effet isolé d'une variable (température, humidité) est celui appris par le modèle et reste modeste. Les anomalies sont des écarts statistiques, pas des diagnostics.


## Refonte de l'interface (v2 — thème blanc & vert)

Seule la présentation a changé : `assets/style.css`, `utils/ui.py` (composants : cartes KPI à anneau, cartes à courbe, activités, barre supérieure), `app.py` (navigation par sections + barre supérieure), `pages/1_Dashboard.py` (nouvelle mise en page) et `.streamlit/config.toml`. Les services, la base SQLite, le modèle Spark (`model/electricity_model/`) et l'ordre des 8 variables sont inchangés.

Windows (PowerShell) :

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Aucune dépendance supplémentaire. Le bouton « Mode sombre » (bas de la sidebar) reste disponible ; le mode clair est le mode par défaut.

## Nouvelles fonctionnalités — prévision, heatmap et assistant

Trois pages complémentaires sont disponibles dans la navigation :

- **Prévision 24 h / 7 jours** (`pages/9_Forecast_Horizon.py`) : utilise le `PipelineModel` existant heure par heure. La consommation prédite à une heure devient `previous_consumption` pour l'heure suivante. La température et l'humidité sont maintenues constantes selon les hypothèses choisies par l'utilisateur ; le statut de jour férié est réglable. Ce sont des projections conditionnelles, pas des mesures ni une prévision météo.
- **Heatmap de consommation** (`pages/10_Consumption_Heatmap.py`) : agrège le dataset actif par jour de semaine et heure, en moyenne, somme ou nombre de mesures.
- **Assistant énergétique** (`pages/11_Energy_Assistant.py`) : assistant analytique local basé sur les statistiques du dataset actif et l'historique SQLite. Il répond à un ensemble de questions sur les moyennes, pics horaires, jours les plus consommateurs, anomalies et dernières prédictions. Il n'appelle pas de LLM externe et ne prétend pas répondre à des questions hors de ces données.

Ces pages ne modifient ni le PipelineModel, ni les noms ou l'ordre des huit variables, ni les prédictions existantes. Elles s'appuient sur les données synthétiques du projet et affichent cette limite.
