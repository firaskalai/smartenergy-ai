"""Test 1 — chargement du modèle original + contrôles de structure/compatibilité."""
import json

import pytest

from services import spark_service as ss
from services.spark_service import ModelIncompatibleError, ModelNotFoundError
from utils.validators import FEATURE_COLS


def _fake_model(tmp_path, input_cols=None, version="4.0.5", with_stages=True, with_metadata=True):
    root = tmp_path / "m"
    (root / "metadata").mkdir(parents=True)
    if with_metadata:
        (root / "metadata" / "part-00000").write_text(json.dumps(
            {"class": "org.apache.spark.ml.PipelineModel", "timestamp": 1700000000000, "sparkVersion": version, "uid": "p"}))
    if with_stages:
        (root / "stages" / "0_VectorAssembler_x" / "metadata").mkdir(parents=True)
        (root / "stages" / "1_DecisionTreeRegressor_y" / "metadata").mkdir(parents=True)
        (root / "stages" / "0_VectorAssembler_x" / "metadata" / "part-00000").write_text(json.dumps(
            {"class": "org.apache.spark.ml.feature.VectorAssembler", "sparkVersion": version, "uid": "a",
             "paramMap": {"inputCols": input_cols or FEATURE_COLS, "outputCol": "features"}}))
        (root / "stages" / "1_DecisionTreeRegressor_y" / "metadata" / "part-00000").write_text(json.dumps(
            {"class": "org.apache.spark.ml.regression.DecisionTreeRegressionModel", "sparkVersion": version, "uid": "d",
             "paramMap": {"featuresCol": "features"}}))
    return root


def test_missing_folder_gives_explicit_error(tmp_path):
    with pytest.raises(ModelNotFoundError):
        ss.inspect_model_dir(tmp_path / "absent")


def test_missing_stages_folder(tmp_path):
    with pytest.raises(ModelIncompatibleError, match="stages"):
        ss.inspect_model_dir(_fake_model(tmp_path, with_stages=False))


def test_wrong_feature_order_is_rejected(tmp_path):
    info = ss.inspect_model_dir(_fake_model(tmp_path, input_cols=list(reversed(FEATURE_COLS))))
    with pytest.raises(ModelIncompatibleError, match="Variables du modèle"):
        ss.verify_pipeline_structure(info)


def test_correct_structure_accepted(tmp_path):
    info = ss.inspect_model_dir(_fake_model(tmp_path))
    ss.verify_pipeline_structure(info)


def test_spark_major_version_mismatch(tmp_path):
    info = ss.inspect_model_dir(_fake_model(tmp_path, version="3.5.1"))
    with pytest.raises(ModelIncompatibleError):
        ss.check_compatibility(info)


def test_java_is_compatible():
    assert ss.ensure_java()["major"] >= 17


def test_original_model_loads(model_bundle):
    assert model_bundle.model_class.endswith("RegressionModel")
    assert model_bundle.model_uid
    assert [type(s).__name__ for s in model_bundle.model.stages][0] == "VectorAssembler"
    assert list(model_bundle.model.stages[0].getInputCols()) == FEATURE_COLS   # ordre exact conservé
    assert model_bundle.self_test_kwh is not None and model_bundle.self_test_kwh > 0
