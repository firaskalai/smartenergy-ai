"""Chemins, constantes et petites fonctions de format (sans dépendance Streamlit)."""
from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DAY_NAMES_FR = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
DAY_SHORT_FR = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
MONTH_NAMES_FR = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août",
                  "Septembre", "Octobre", "Novembre", "Décembre"]
MONTH_SHORT_FR = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]

SYNTHETIC_NOTICE = ("Les données du projet sont **synthétiques** (générées par simulation dans le notebook "
                    "d'entraînement). Elles ne proviennent d'aucun compteur électrique réel ou connecté.")


def get_model_path() -> Path:
    """Chemin du PipelineModel (configurable via la variable d'environnement SMARTENERGY_MODEL_PATH)."""
    custom = os.environ.get("SMARTENERGY_MODEL_PATH")
    path = Path(custom).expanduser() if custom else PROJECT_ROOT / "model" / "electricity_model"
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def get_data_path() -> Path:
    custom = os.environ.get("SMARTENERGY_DATA_PATH")
    return Path(custom).expanduser() if custom else PROJECT_ROOT / "data" / "electricity_consumption.csv"


def get_db_path() -> Path:
    custom = os.environ.get("SMARTENERGY_DB_PATH")
    return Path(custom).expanduser() if custom else PROJECT_ROOT / "data" / "smartenergy.db"


def safe_message(text: object) -> str:
    """Retire les chemins absolus d'un message d'erreur avant affichage à l'utilisateur."""
    msg = str(text)
    msg = msg.replace(str(PROJECT_ROOT), "<projet>")
    msg = msg.replace(str(Path.home()), "~")
    msg = re.sub(r"(file:)?(/[A-Za-z0-9_.\-]+){3,}", "<chemin>", msg)
    msg = re.sub(r"[A-Za-z]:\\[^\s'\"]+", "<chemin>", msg)
    return msg


def fmt_kwh(value, digits: int = 1) -> str:
    return "—" if value is None else f"{value:,.{digits}f} kWh".replace(",", " ")


def fmt_int(value) -> str:
    return f"{int(value):,}".replace(",", " ")


def fmt_pct(value, digits: int = 1, signed: bool = True) -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}f} %" if signed else f"{value:.{digits}f} %"


def hour_label(h: int) -> str:
    return f"{int(h):02d} h"
