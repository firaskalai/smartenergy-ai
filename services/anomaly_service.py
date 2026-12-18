"""Détection statistique de consommations inhabituelles (méthodes transparentes, sans boîte noire).

Une « anomalie » est un écart statistique par rapport à une référence (profil habituel de la même heure et du
même type de jour, ou prédiction du modèle). Ce n'est PAS un diagnostic de panne ni de défaut d'équipement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from services.analytics_service import with_calendar
from utils.validators import TARGET_COL

METHODS = {
    "iqr_context": "IQR contextuel (heure × type de jour)",
    "zscore_context": "Z-score contextuel (heure × type de jour)",
    "iqr_global": "IQR global",
    "zscore_global": "Z-score global",
    "model_residual": "Résidu du modèle Spark (réel − prédit)",
}
DEFAULT_THRESHOLD = {"iqr_context": 1.5, "zscore_context": 3.0, "iqr_global": 1.5, "zscore_global": 3.0,
                     "model_residual": 3.0}
LEVELS = ["Faible", "Modéré", "Élevé"]
MIN_GROUP = 10  # taille minimale d'un groupe avant repli sur les statistiques globales


def day_type(df: pd.DataFrame) -> pd.Series:
    d = with_calendar(df)
    kind = pd.Series("Semaine", index=df.index)
    kind[d["_dow"] >= 5] = "Week-end"
    if "is_holiday" in df.columns:
        kind[df["is_holiday"] == 1] = "Férié"
    return kind


def _group_stat(values: pd.Series, groups: pd.Series, func, global_value):
    stat = values.groupby(groups).transform(func)
    size = values.groupby(groups).transform("size")
    return stat.where(size >= MIN_GROUP, global_value)


def _level_from_excess(excess: float, step: float) -> str:
    """excess : dépassement au-delà du seuil, `step` : taille d'un palier."""
    if excess < step:
        return LEVELS[0]
    return LEVELS[1] if excess < 3 * step else LEVELS[2]


def detect_anomalies(df: pd.DataFrame, method: str = "zscore_context", threshold: float | None = None,
                     predictions: pd.Series | None = None) -> pd.DataFrame:
    """Renvoie les consommations inhabituelles (une ligne par anomalie), triées par score décroissant."""
    if method not in METHODS:
        raise ValueError(f"Méthode inconnue : {method}")
    if TARGET_COL not in df.columns or "timestamp" not in df.columns:
        raise ValueError("Les colonnes « timestamp » et « consumption_kwh » sont nécessaires.")
    k = DEFAULT_THRESHOLD[method] if threshold is None else float(threshold)
    d = with_calendar(df)
    y = d[TARGET_COL].astype(float)
    ctx = pd.Series(["Toutes"] * len(d), index=d.index)
    if method.endswith("_context"):
        dtype_ = day_type(df)
        groups = d["_hour"].astype(int).astype(str) + "|" + dtype_
        ctx = dtype_
    else:
        groups = pd.Series("all", index=d.index)

    if method == "model_residual":
        if predictions is None:
            raise ValueError("Les prédictions du modèle sont nécessaires pour la méthode « résidu ».")
        pred = pd.Series(np.asarray(predictions, float), index=d.index)
        resid = y - pred
        mu, sd = float(resid.mean()), float(resid.std(ddof=0)) or 1.0
        score = (resid - mu) / sd
        reference = pred
        mask = score.abs() >= k
        level = score.abs().map(lambda s: _level_from_excess(s - k, 0.5))
    elif method.startswith("zscore"):
        mean = _group_stat(y, groups, "mean", float(y.mean()))
        std = _group_stat(y, groups, lambda s: s.std(ddof=0), float(y.std(ddof=0))).replace(0, np.nan)
        score = ((y - mean) / std).fillna(0.0)
        reference = mean
        mask = score.abs() >= k
        level = score.abs().map(lambda s: _level_from_excess(s - k, 0.5))
    else:  # iqr
        q1 = _group_stat(y, groups, lambda s: s.quantile(0.25), float(y.quantile(0.25)))
        q3 = _group_stat(y, groups, lambda s: s.quantile(0.75), float(y.quantile(0.75)))
        iqr = (q3 - q1).replace(0, np.nan)
        lower, upper = q1 - k * iqr, q3 + k * iqr
        above = (y - upper).clip(lower=0)
        below = (lower - y).clip(lower=0)
        distance = ((above + below) / iqr).fillna(0.0)          # distance au-delà de la clôture, en IQR
        score = np.where(y > upper, distance, np.where(y < lower, -distance, 0.0))
        score = pd.Series(score, index=d.index)
        reference = _group_stat(y, groups, "median", float(y.median()))
        mask = (y > upper) | (y < lower)
        level = distance.map(lambda s: LEVELS[0] if s < 0.5 else (LEVELS[1] if s < 1.5 else LEVELS[2]))

    out = pd.DataFrame({
        "timestamp": d["timestamp"], "observed_kwh": y, "reference_kwh": reference,
        "deviation_kwh": y - reference, "deviation_pct": (y - reference) / reference * 100.0,
        "score": score, "direction": np.where(y >= reference, "supérieure", "inférieure"),
        "level": level, "context": ctx, "hour": d["_hour"],
    })[mask.to_numpy()]
    out["method"] = METHODS[method]
    return out.reindex(out["score"].abs().sort_values(ascending=False).index)


def summarize(anomalies: pd.DataFrame, total_rows: int) -> dict:
    if anomalies.empty:
        return {"count": 0, "share_pct": 0.0, "by_level": {}, "top_hours": [], "high_share_pct": 0.0}
    by_level = anomalies["level"].value_counts().to_dict()
    hours = anomalies["hour"].value_counts().head(3)
    return {"count": int(len(anomalies)), "share_pct": len(anomalies) / total_rows * 100.0,
            "by_level": {lvl: int(by_level.get(lvl, 0)) for lvl in LEVELS},
            "top_hours": [(int(h), int(n)) for h, n in hours.items()],
            "high_share_pct": float((anomalies["direction"] == "supérieure").mean() * 100.0)}
