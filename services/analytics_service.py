"""Analyses de l'historique (pandas) : chargement, contrôle qualité, nettoyage, agrégations, tendances."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

from utils.validators import FEATURE_COLS, FLOAT_FEATURES, INT_FEATURES, RANGES, TARGET_COL

MAX_UPLOAD_MB = 50
NUMERIC_COLS = FEATURE_COLS + [TARGET_COL]


# ----------------------------------------------------------------------------- chargement
def read_csv_any(source) -> pd.DataFrame:
    """Lit un chemin ou un fichier téléversé (encodage UTF-8/latin-1, séparateur , ; ou tabulation)."""
    if isinstance(source, (str, Path)):
        raw = Path(source).read_bytes()
    else:
        raw = source.getvalue() if hasattr(source, "getvalue") else source.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"Fichier trop volumineux (maximum {MAX_UPLOAD_MB} Mo).")
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    try:
        sep = csv.Sniffer().sniff(text[:5000], delimiters=",;\t").delimiter
    except csv.Error:
        sep = ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise ValueError("Le fichier CSV ne contient aucune ligne.")
    return df


def add_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Crée/normalise la colonne `timestamp` (datetime) à partir de timestamp, ou date (+ hour)."""
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    elif "date" in out.columns:
        base = pd.to_datetime(out["date"], errors="coerce")
        if "hour" in out.columns:
            base = base + pd.to_timedelta(pd.to_numeric(out["hour"], errors="coerce"), unit="h")
        out["timestamp"] = base
    return out


def has_time(df: pd.DataFrame) -> bool:
    return "timestamp" in df.columns or "date" in df.columns


# ----------------------------------------------------------------------------- contrôle qualité
def inspect_dataframe(df: pd.DataFrame) -> dict:
    """Rapport de validation d'un CSV importé (sans le modifier)."""
    work = add_timestamp(df)
    report = {
        "rows": int(len(df)), "columns": list(df.columns),
        "missing_target": TARGET_COL not in df.columns,
        "missing_time": not has_time(df),
        "missing_features": [c for c in FEATURE_COLS if c not in df.columns],
        "duplicates": int(df.duplicated().sum()),
        "missing_values": {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()},
        "invalid_time": int(work["timestamp"].isna().sum()) if "timestamp" in work else 0,
        "non_numeric": {}, "out_of_range": {},
    }
    for col in NUMERIC_COLS:
        if col in df.columns:
            num = pd.to_numeric(df[col], errors="coerce")
            bad = int((num.isna() & df[col].notna()).sum())
            if bad:
                report["non_numeric"][col] = bad
            if col in RANGES:
                low, high = RANGES[col]
                n_out = int(((num < low) | (num > high)).sum())
                if n_out:
                    report["out_of_range"][col] = n_out
            elif col == TARGET_COL:
                n_out = int((num <= 0).sum())
                if n_out:
                    report["out_of_range"][col] = n_out
    report["ready_for_analytics"] = not report["missing_target"] and not report["missing_time"]
    report["ready_for_prediction"] = not report["missing_features"]
    return report


def clean_dataframe(df: pd.DataFrame, drop_duplicates: bool = True, impute: bool = True) -> tuple[pd.DataFrame, dict]:
    """Nettoyage transparent (mêmes règles que le notebook) et rapport chiffré.

    - doublons exacts supprimés ;
    - colonnes numériques converties (valeurs non numériques -> manquantes) ;
    - valeurs hors plage -> manquantes ;
    - température / humidité manquantes -> médiane (option) ; aucune autre variable n'est inventée ;
    - lignes sans horodatage, sans cible ou avec une variable explicative manquante -> supprimées.
    """
    rep = {"rows_before": int(len(df)), "duplicates_removed": 0, "set_missing_out_of_range": {},
           "imputed": {}, "dropped_incomplete": 0}
    work = df.copy()
    if drop_duplicates:
        before = len(work)
        work = work.drop_duplicates()
        rep["duplicates_removed"] = before - len(work)
    for col in NUMERIC_COLS:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    for col, (low, high) in RANGES.items():
        if col in work.columns:
            bad = (work[col] < low) | (work[col] > high)
            if bad.any():
                rep["set_missing_out_of_range"][col] = int(bad.sum())
                work.loc[bad, col] = np.nan
    if TARGET_COL in work.columns:
        bad = work[TARGET_COL] <= 0
        if bad.any():
            rep["set_missing_out_of_range"][TARGET_COL] = int(bad.sum())
            work.loc[bad, TARGET_COL] = np.nan
    if impute:
        for col in ("temperature", "humidity"):
            if col in work.columns and work[col].isna().any():
                rep["imputed"][col] = int(work[col].isna().sum())
                work[col] = work[col].fillna(work[col].median())
    work = add_timestamp(work)
    required = [c for c in ["timestamp", TARGET_COL] if c in work.columns]
    required += [c for c in FEATURE_COLS if c in work.columns]
    before = len(work)
    work = work.dropna(subset=required)
    rep["dropped_incomplete"] = before - len(work)
    for col in INT_FEATURES:
        if col in work.columns:
            work[col] = work[col].astype("int64")
    if "timestamp" in work.columns:
        work = work.sort_values("timestamp")
    work = work.reset_index(drop=True)
    rep["rows_after"] = int(len(work))
    return work, rep


# ----------------------------------------------------------------------------- caractéristiques calendaires
def with_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute _hour / _dow / _month / _date dérivés de `timestamp` quand les colonnes d'origine manquent."""
    out = df.copy()
    ts = out["timestamp"] if "timestamp" in out.columns else None
    out["_hour"] = out["hour"] if "hour" in out.columns else (ts.dt.hour if ts is not None else np.nan)
    out["_dow"] = out["day_of_week"] if "day_of_week" in out.columns else (ts.dt.dayofweek if ts is not None else np.nan)
    out["_month"] = out["month"] if "month" in out.columns else (ts.dt.month if ts is not None else np.nan)
    out["_date"] = ts.dt.normalize() if ts is not None else pd.NaT
    return out


# ----------------------------------------------------------------------------- indicateurs
def kpis(df: pd.DataFrame) -> dict:
    y = df[TARGET_COL]
    idx_max = y.idxmax()
    return {"n": int(len(df)), "total_kwh": float(y.sum()), "mean_kwh": float(y.mean()),
            "max_kwh": float(y.max()), "max_at": df.loc[idx_max, "timestamp"] if "timestamp" in df else None,
            "min_kwh": float(y.min()), "std_kwh": float(y.std()),
            "start": df["timestamp"].min() if "timestamp" in df else None,
            "end": df["timestamp"].max() if "timestamp" in df else None}


def mean_by(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """key ∈ {'_hour','_dow','_month'}"""
    d = with_calendar(df) if key not in df.columns else df
    out = d.groupby(key)[TARGET_COL].agg(["mean", "median", "count"]).reset_index()
    return out.rename(columns={key: "key", "mean": "mean_kwh", "median": "median_kwh"})


def resample_series(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """freq ∈ {'h','D','W','MS'} -> colonnes timestamp, mean_kwh, total_kwh."""
    s = df.set_index("timestamp")[TARGET_COL]
    out = s.resample(freq).agg(["mean", "sum"]).dropna().reset_index()
    return out.rename(columns={"mean": "mean_kwh", "sum": "total_kwh"})


def temperature_bands(df: pd.DataFrame) -> pd.DataFrame | None:
    if "temperature" not in df.columns:
        return None
    bins = [-np.inf, 10, 20, 25, 30, np.inf]
    labels = ["< 10 °C", "10-20 °C", "20-25 °C", "25-30 °C", "≥ 30 °C"]
    band = pd.cut(df["temperature"], bins=bins, labels=labels, right=False)
    out = df.groupby(band, observed=True)[TARGET_COL].agg(["mean", "count"]).reset_index()
    return out.rename(columns={"temperature": "band", "mean": "mean_kwh", "count": "n"})


def weekday_vs_weekend(df: pd.DataFrame) -> dict | None:
    d = with_calendar(df)
    if d["_dow"].isna().all():
        return None
    weekend = d["_dow"] >= 5
    if weekend.sum() == 0 or (~weekend).sum() == 0:
        return None
    wd, we = float(d.loc[~weekend, TARGET_COL].mean()), float(d.loc[weekend, TARGET_COL].mean())
    return {"weekday_kwh": wd, "weekend_kwh": we, "diff_pct": (we - wd) / wd * 100.0}


def trend_summary(df: pd.DataFrame) -> dict | None:
    """Tendance linéaire de la consommation moyenne journalière (pente en kWh par 30 jours, R²)."""
    if "timestamp" not in df.columns:
        return None
    daily = resample_series(df, "D")
    if len(daily) < 14:
        return None
    x = (daily["timestamp"] - daily["timestamp"].min()).dt.days.to_numpy(dtype=float)
    y = daily["mean_kwh"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res, ss_tot = float(((y - pred) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return {"slope_per_30d": float(slope * 30), "r2": 1 - ss_res / ss_tot if ss_tot else 0.0, "days": int(len(daily))}


def describe(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in NUMERIC_COLS if c in df.columns]
    return df[cols].describe().T.round(2)


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "r2": 1 - float((err ** 2).sum()) / ss_tot if ss_tot else float("nan")}
