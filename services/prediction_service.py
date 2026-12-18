"""Service de prédiction : valide les entrées, appelle le PipelineModel Spark chargé, journalise l'historique.

Toutes les valeurs renvoyées proviennent de `PipelineModel.transform()` : il n'existe aucun calcul de repli.
"""
from __future__ import annotations

import pandas as pd

from database import db_manager
from services import spark_service
from services.spark_service import ModelBundle
from utils.validators import (FEATURE_COLS, TARGET_COL, ValidationError, consistency_warnings,
                              validate_dataframe, validate_single)

STABLE_THRESHOLD_PCT = 0.5


def variation(predicted: float, previous: float) -> tuple[float | None, str]:
    """Variation en % de la prédiction par rapport à la consommation précédente + sens."""
    if previous is None or previous <= 0:
        return None, "indéterminé"
    pct = (predicted - previous) / previous * 100.0
    if abs(pct) < STABLE_THRESHOLD_PCT:
        return pct, "stable"
    return pct, "hausse" if pct > 0 else "baisse"


class PredictionService:
    def __init__(self, bundle: ModelBundle | None = None, db_path=None):
        self._bundle = bundle
        self.db_path = db_path

    @property
    def bundle(self) -> ModelBundle:
        if self._bundle is None:
            self._bundle = spark_service.get_model_bundle()
        return self._bundle

    @property
    def model_info(self) -> str:
        return f"{self.bundle.model_class} / Spark {self.bundle.saved_spark_version}"

    # ------------------------------------------------------------------ une ligne
    def predict_single(self, values: dict, kind: str = "manual", save: bool = True) -> dict:
        clean = validate_single(values)
        warnings = consistency_warnings(clean)
        pred = float(spark_service.predict(self.bundle.model, pd.DataFrame([dict(clean)]))[0])
        pct, direction = variation(pred, clean["previous_consumption"])
        result = {"prediction_id": db_manager.new_id(), "created_at": db_manager.now_iso(), "kind": kind,
                  "inputs": dict(clean), "predicted_kwh": pred,
                  "previous_kwh": clean["previous_consumption"], "variation_pct": pct,
                  "direction": direction, "warnings": warnings}
        if save:
            db_manager.save_predictions([{"prediction_id": result["prediction_id"], "created_at": result["created_at"],
                                          "kind": kind, "batch_id": None, **clean, "predicted_kwh": pred,
                                          "model_info": self.model_info}], self.db_path)
        return result

    # ------------------------------------------------------------------ plusieurs lignes
    def predict_dataframe(self, df: pd.DataFrame, kind: str = "csv_batch", save: bool = True) -> pd.DataFrame:
        """Renvoie une copie de `df` avec la colonne `predicted_kwh` (ordre des lignes conservé)."""
        clean = validate_dataframe(df)
        preds = spark_service.predict(self.bundle.model, clean)
        out = df.copy()
        out["predicted_kwh"] = preds
        if save:
            batch_id = db_manager.new_id()
            created = db_manager.now_iso()
            records = []
            for row, pred in zip(clean.to_dict("records"), preds):
                records.append({"prediction_id": db_manager.new_id(), "created_at": created, "kind": kind,
                                "batch_id": batch_id, **row, "predicted_kwh": float(pred),
                                "model_info": self.model_info})
            db_manager.save_predictions(records, self.db_path)
            out.attrs["batch_id"] = batch_id
        return out

    # ------------------------------------------------------------------ scénarios (simulateur)
    def predict_scenarios(self, scenarios: list[dict], save: bool = True) -> pd.DataFrame:
        """Chaque scénario est une ligne de 8 variables envoyée au vrai modèle. Le 1er est la référence."""
        if len(scenarios) < 2:
            raise ValidationError("Au moins deux scénarios sont nécessaires pour une comparaison.")
        frame = pd.DataFrame([{k: s[k] for k in FEATURE_COLS} for s in scenarios])
        names = [s.get("name", f"Scénario {i + 1}") for i, s in enumerate(scenarios)]
        scored = self.predict_dataframe(frame, kind="simulation", save=save)
        scored.insert(0, "scenario", names)
        ref = scored["predicted_kwh"].iloc[0]
        scored["delta_kwh"] = scored["predicted_kwh"] - ref
        scored["delta_pct"] = (scored["delta_kwh"] / ref * 100.0) if ref else float("nan")
        return scored


def evaluate_against_target(df_with_pred: pd.DataFrame) -> dict | None:
    """RMSE / MAE / R² entre `consumption_kwh` et `predicted_kwh` (pandas, sans réentraînement)."""
    if TARGET_COL not in df_with_pred.columns or "predicted_kwh" not in df_with_pred.columns:
        return None
    d = df_with_pred[[TARGET_COL, "predicted_kwh"]].dropna()
    if d.empty:
        return None
    err = d["predicted_kwh"] - d[TARGET_COL]
    ss_res = float((err ** 2).sum())
    ss_tot = float(((d[TARGET_COL] - d[TARGET_COL].mean()) ** 2).sum())
    return {"rmse": float((err ** 2).mean() ** 0.5), "mae": float(err.abs().mean()),
            "r2": 1 - ss_res / ss_tot if ss_tot else float("nan"), "n": int(len(d))}
