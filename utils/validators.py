"""Validation des entrées (aucune dépendance à Streamlit ni à Spark).

Les noms ET l'ordre des variables sont ceux du notebook d'entraînement : le PipelineModel
sauvegardé contient déjà le VectorAssembler configuré avec cette liste exacte.
"""
from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np
import pandas as pd

FEATURE_COLS = ["hour", "day_of_week", "month", "temperature", "humidity",
                "is_weekend", "is_holiday", "previous_consumption"]
TARGET_COL = "consumption_kwh"

INT_FEATURES = ["hour", "day_of_week", "month", "is_weekend", "is_holiday"]
FLOAT_FEATURES = ["temperature", "humidity", "previous_consumption"]

# Plages physiquement plausibles (validation dure).
RANGES = {
    "hour": (0, 23), "day_of_week": (0, 6), "month": (1, 12),
    "temperature": (-30.0, 55.0), "humidity": (0.0, 100.0),
    "is_weekend": (0, 1), "is_holiday": (0, 1),
    "previous_consumption": (0.0, 100_000.0),
}
LABELS = {
    "hour": "Heure", "day_of_week": "Jour de la semaine", "month": "Mois",
    "temperature": "Température (°C)", "humidity": "Humidité (%)",
    "is_weekend": "Week-end", "is_holiday": "Jour férié",
    "previous_consumption": "Consommation précédente (kWh)",
}
MAX_BATCH_ROWS = 200_000


class ValidationError(ValueError):
    """Erreur de validation ; `errors` contient la liste des problèmes détectés."""

    def __init__(self, errors):
        self.errors = [errors] if isinstance(errors, str) else list(errors)
        super().__init__(" | ".join(self.errors))


def _to_number(name: str, value):
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip().replace(",", "."))
        except ValueError:
            raise ValidationError(f"{LABELS[name]} : « {value} » n'est pas un nombre.")
    else:
        raise ValidationError(f"{LABELS[name]} : type non supporté ({type(value).__name__}).")
    if math.isnan(number) or math.isinf(number):
        raise ValidationError(f"{LABELS[name]} : valeur manquante ou infinie.")
    return number


def validate_single(values: dict) -> "OrderedDict[str, float | int]":
    """Valide un dictionnaire de 8 variables et le renvoie dans l'ordre exact du modèle."""
    if not isinstance(values, dict):
        raise ValidationError("Les entrées doivent être un dictionnaire de variables.")
    errors = []
    missing = [c for c in FEATURE_COLS if c not in values]
    extra = [c for c in values if c not in FEATURE_COLS]
    if missing:
        errors.append("Variables manquantes : " + ", ".join(missing))
    if extra:
        errors.append("Variables inattendues : " + ", ".join(map(str, extra)))
    clean: "OrderedDict[str, float | int]" = OrderedDict()
    for name in FEATURE_COLS:
        if name not in values:
            continue
        try:
            number = _to_number(name, values[name])
        except ValidationError as exc:
            errors.extend(exc.errors)
            continue
        low, high = RANGES[name]
        if not (low <= number <= high):
            errors.append(f"{LABELS[name]} : {number:g} hors de la plage autorisée [{low:g} ; {high:g}].")
            continue
        if name in INT_FEATURES:
            if number != int(number):
                errors.append(f"{LABELS[name]} : une valeur entière est attendue (reçu {number:g}).")
                continue
            clean[name] = int(number)
        else:
            clean[name] = float(number)
    if errors:
        raise ValidationError(errors)
    return clean


def consistency_warnings(clean: dict) -> list[str]:
    """Avertissements non bloquants (incohérences logiques entre variables)."""
    warnings = []
    if "day_of_week" in clean and "is_weekend" in clean:
        expected = 1 if clean["day_of_week"] >= 5 else 0
        if clean["is_weekend"] != expected:
            warnings.append("Incohérence : is_weekend ne correspond pas à day_of_week "
                            "(0 = lundi … 6 = dimanche ; samedi et dimanche = week-end).")
    return warnings


def missing_columns(df: pd.DataFrame, required=FEATURE_COLS) -> list[str]:
    return [c for c in required if c not in df.columns]


def validate_dataframe(df: pd.DataFrame, max_rows: int = MAX_BATCH_ROWS) -> pd.DataFrame:
    """Validation stricte avant prédiction : colonnes, types, plages. Renvoie les 8 colonnes typées."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValidationError("Aucune ligne à prédire.")
    if len(df) > max_rows:
        raise ValidationError(f"Trop de lignes ({len(df)}) : maximum {max_rows}.")
    missing = missing_columns(df)
    if missing:
        raise ValidationError("Colonnes manquantes : " + ", ".join(missing))
    out = pd.DataFrame(index=df.index)
    errors = []
    for name in FEATURE_COLS:
        series = pd.to_numeric(df[name], errors="coerce").astype("float64")
        bad_nan = int(series.isna().sum())
        if bad_nan:
            errors.append(f"{LABELS[name]} : {bad_nan} valeur(s) manquante(s) ou non numérique(s).")
            continue
        if not np.isfinite(series.to_numpy()).all():
            errors.append(f"{LABELS[name]} : valeurs infinies.")
            continue
        low, high = RANGES[name]
        bad_range = int(((series < low) | (series > high)).sum())
        if bad_range:
            errors.append(f"{LABELS[name]} : {bad_range} valeur(s) hors de [{low:g} ; {high:g}].")
            continue
        if name in INT_FEATURES:
            if (series != series.round()).any():
                errors.append(f"{LABELS[name]} : des valeurs non entières ont été trouvées.")
                continue
            out[name] = series.astype("int64")
        else:
            out[name] = series
    if errors:
        raise ValidationError(errors)
    return out[FEATURE_COLS]
