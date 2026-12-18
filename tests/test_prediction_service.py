"""Tests 2, 3 et 5 — prédiction sur une ligne, sur plusieurs lignes, sauvegarde de l'historique."""
import numpy as np
import pandas as pd
import pytest

from database import db_manager
from services.prediction_service import PredictionService, evaluate_against_target, variation
from tests.conftest import VALID_ROW
from utils.validators import FEATURE_COLS, ValidationError


@pytest.fixture()
def svc(model_bundle, tmp_db):
    return PredictionService(model_bundle, db_path=tmp_db)


def test_single_row_prediction(svc, tmp_db):
    res = svc.predict_single(VALID_ROW)
    assert np.isfinite(res["predicted_kwh"]) and 0 < res["predicted_kwh"] < 5000
    assert res["direction"] in {"hausse", "baisse", "stable"}
    assert res["variation_pct"] == pytest.approx((res["predicted_kwh"] - 480.0) / 480.0 * 100)
    again = svc.predict_single(VALID_ROW, save=False)
    assert again["predicted_kwh"] == pytest.approx(res["predicted_kwh"])          # déterministe


def test_invalid_input_never_reaches_spark(svc):
    with pytest.raises(ValidationError):
        svc.predict_single({**VALID_ROW, "hour": 99})


def test_multi_row_prediction_keeps_order(svc):
    frame = pd.DataFrame([{**VALID_ROW, "hour": h} for h in (3, 8, 14, 20, 23)])
    out = svc.predict_dataframe(frame, save=False)
    assert len(out) == 5 and out["predicted_kwh"].notna().all()
    singles = [svc.predict_single(r, save=False)["predicted_kwh"] for r in frame.to_dict("records")]
    assert out["predicted_kwh"].tolist() == pytest.approx(singles)              # même ordre, mêmes valeurs
    assert out["predicted_kwh"].nunique() > 1                                    # le modèle réagit aux entrées


def test_multi_row_on_project_data(svc, project_df):
    sample = project_df.head(500)
    out = svc.predict_dataframe(sample, save=False)
    metrics = evaluate_against_target(out)
    assert metrics["n"] == 500 and metrics["r2"] > 0.5                           # prédictions cohérentes avec les mesures


def test_scenarios_use_real_model(svc):
    res = svc.predict_scenarios([{**VALID_ROW, "name": "18", "temperature": 18.0},
                                 {**VALID_ROW, "name": "30", "temperature": 30.0}], save=False)
    assert res["delta_kwh"].iloc[0] == 0 and res["delta_kwh"].iloc[1] == pytest.approx(
        res["predicted_kwh"].iloc[1] - res["predicted_kwh"].iloc[0])


def test_history_is_saved_and_exportable(svc, tmp_db):
    r1 = svc.predict_single(VALID_ROW)
    svc.predict_dataframe(pd.DataFrame([VALID_ROW, {**VALID_ROW, "hour": 3}]), kind="csv_batch")
    svc.predict_scenarios([{**VALID_ROW, "name": "a"}, {**VALID_ROW, "name": "b", "temperature": 20.0}])
    hist = db_manager.export_history(tmp_db)
    assert len(hist) == 5 and hist["prediction_id"].is_unique
    assert set(hist["kind"]) == {"manual", "csv_batch", "simulation"}
    assert {"created_at", "predicted_kwh", *FEATURE_COLS} <= set(hist.columns)
    assert r1["prediction_id"] in set(hist["prediction_id"])
    assert db_manager.count_predictions(db_path=tmp_db) == 5
    assert db_manager.last_prediction(tmp_db) is not None


def test_variation_helper():
    assert variation(110, 100) == (pytest.approx(10.0), "hausse")
    assert variation(90, 100)[1] == "baisse" and variation(100.1, 100)[1] == "stable" and variation(5, 0)[0] is None
