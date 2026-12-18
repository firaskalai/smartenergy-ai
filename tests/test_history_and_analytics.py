"""Historique SQLite (sans Spark) + analyses, anomalies, recommandations, rapport PDF."""
import numpy as np
import pandas as pd
import pytest

from database import db_manager as db
from services import analytics_service as an
from services import anomaly_service as av
from services import recommendation_service as rs
from services.report_service import build_report
from tests.conftest import VALID_ROW


def _record(**kw):
    return {"prediction_id": db.new_id(), "kind": "manual", **VALID_ROW, "predicted_kwh": 500.0, **kw}


def test_history_roundtrip_and_injection_safety(tmp_db):
    db.save_predictions([_record(), _record(kind="simulation")], tmp_db)
    assert db.count_predictions(db_path=tmp_db) == 2
    assert len(db.list_predictions(kind="simulation", db_path=tmp_db)) == 1
    assert len(db.list_predictions(kind="x'; DROP TABLE predictions;--", db_path=tmp_db)) == 0
    assert db.count_predictions(db_path=tmp_db) == 2          # la table existe toujours
    db.set_setting("tariff", "0.2", tmp_db)
    assert db.get_setting("tariff", db_path=tmp_db) == "0.2"
    db.clear_history(tmp_db)
    assert db.count_predictions(db_path=tmp_db) == 0


def test_cleaning_matches_notebook(project_df):
    assert len(project_df) == 17544 and project_df.isna().sum().sum() == 0
    assert project_df["timestamp"].is_monotonic_increasing


def test_inspect_detects_problems():
    df = pd.DataFrame({"timestamp": ["2024-01-01 00:00", "2024-01-01 00:00", "bad"], "consumption_kwh": [10, 10, "x"],
                       "temperature": [20, 20, 99]})
    rep = an.inspect_dataframe(df)
    assert rep["duplicates"] == 1 and rep["invalid_time"] == 1 and rep["out_of_range"].get("temperature") == 1
    assert rep["missing_features"] and not rep["ready_for_prediction"]


def test_anomalies_find_injected_spike(project_df):
    d = project_df.copy()
    d.loc[100, "consumption_kwh"] = d["consumption_kwh"].max() * 2
    for m in ("zscore_context", "iqr_context"):
        out = av.detect_anomalies(d, m)
        assert 100 in out.index and out.loc[100, "level"] == "Élevé" and out.loc[100, "direction"] == "supérieure"
    with pytest.raises(ValueError):
        av.detect_anomalies(d, "model_residual")             # prédictions obligatoires


def test_recommendations_are_evidence_based(project_df):
    recs = rs.build_recommendations(project_df, av.detect_anomalies(project_df, "zscore_context"))
    assert recs and all(r["evidence"] and r["source"] for r in recs)
    assert any(r["id"] == "no_tariff" for r in recs)
    assert not any("€" in r["evidence"] or "TND" in r["evidence"] for r in recs)   # pas de gain financier sans tarif


def test_pdf_report(project_df):
    pdf = build_report(project_df.head(2000), "test", anomalies=av.detect_anomalies(project_df.head(2000)), anomaly_method="z",
                       recommendations=rs.build_recommendations(project_df.head(2000)))
    assert pdf[:4] == b"%PDF" and len(pdf) > 10_000
