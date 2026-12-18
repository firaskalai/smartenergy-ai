"""Test 4 — validation des entrées (sans Spark)."""
import numpy as np
import pandas as pd
import pytest

from tests.conftest import VALID_ROW
from utils.validators import (FEATURE_COLS, ValidationError, consistency_warnings, validate_dataframe,
                              validate_single)


def test_feature_order_is_exact():
    assert FEATURE_COLS == ["hour", "day_of_week", "month", "temperature", "humidity",
                            "is_weekend", "is_holiday", "previous_consumption"]
    shuffled = dict(reversed(list(VALID_ROW.items())))
    assert list(validate_single(shuffled)) == FEATURE_COLS


def test_valid_row_types():
    clean = validate_single({**VALID_ROW, "hour": "20", "temperature": "30,5"})
    assert isinstance(clean["hour"], int) and clean["temperature"] == 30.5


@pytest.mark.parametrize("field,value", [("hour", 24), ("hour", -1), ("day_of_week", 7), ("month", 0), ("month", 13),
                                         ("humidity", 101), ("humidity", -1), ("is_weekend", 2), ("temperature", 80),
                                         ("previous_consumption", -5), ("hour", 3.5), ("temperature", float("nan")),
                                         ("humidity", float("inf")), ("temperature", "abc"), ("hour", None)])
def test_invalid_values_rejected(field, value):
    with pytest.raises(ValidationError):
        validate_single({**VALID_ROW, field: value})


def test_missing_and_extra_variables():
    row = dict(VALID_ROW); row.pop("humidity"); row["foo"] = 1
    with pytest.raises(ValidationError) as exc:
        validate_single(row)
    assert any("manquantes" in e for e in exc.value.errors) and any("inattendues" in e for e in exc.value.errors)


def test_consistency_warning_is_not_blocking():
    clean = validate_single({**VALID_ROW, "day_of_week": 5, "is_weekend": 0})
    assert consistency_warnings(clean)


def test_dataframe_validation():
    df = pd.DataFrame([VALID_ROW, {**VALID_ROW, "hour": 3}])
    out = validate_dataframe(df)
    assert list(out.columns) == FEATURE_COLS and out["hour"].dtype == np.int64
    with pytest.raises(ValidationError):
        validate_dataframe(df.drop(columns=["humidity"]))
    with pytest.raises(ValidationError):
        validate_dataframe(pd.DataFrame([{**VALID_ROW, "hour": 99}]))
    with pytest.raises(ValidationError):
        validate_dataframe(pd.DataFrame([{**VALID_ROW, "temperature": np.nan}]))
    with pytest.raises(ValidationError):
        validate_dataframe(pd.DataFrame(columns=FEATURE_COLS))
