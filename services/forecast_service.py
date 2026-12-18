"""Prévisions horaires récursives avec le PipelineModel Spark existant.

Les variables météo sont maintenues constantes à partir des valeurs choisies par l'utilisateur.
Les jours fériés ne sont pas devinés : ils sont réglables via un paramètre explicite.
"""
from __future__ import annotations
from datetime import timedelta
import pandas as pd
from services.prediction_service import PredictionService
from utils.validators import FEATURE_COLS


def forecast_hours(service: PredictionService, history: pd.DataFrame, horizon: int = 24,
                   temperature: float | None = None, humidity: float | None = None,
                   is_holiday: int = 0) -> pd.DataFrame:
    if history.empty or 'timestamp' not in history or 'consumption_kwh' not in history:
        raise ValueError("L'historique doit contenir timestamp et consumption_kwh.")
    last = history.sort_values('timestamp').iloc[-1]
    last_ts = pd.Timestamp(last['timestamp'])
    temp = float(temperature if temperature is not None else last.get('temperature', 20.0))
    hum = float(humidity if humidity is not None else last.get('humidity', 50.0))
    previous = float(last['consumption_kwh'])
    rows = []
    for step in range(1, int(horizon) + 1):
        ts = last_ts + timedelta(hours=step)
        dow = int(ts.dayofweek)
        rows.append({'timestamp': ts, 'hour': int(ts.hour), 'day_of_week': dow, 'month': int(ts.month),
                     'temperature': temp, 'humidity': hum, 'is_weekend': int(dow >= 5),
                     'is_holiday': int(is_holiday), 'previous_consumption': previous})
        # Le modèle reçoit strictement les 8 features, dans l'ordre défini dans validators.py.
        one = pd.DataFrame([{k: rows[-1][k] for k in FEATURE_COLS}], columns=FEATURE_COLS)
        predicted = float(service.predict_dataframe(one, kind='forecast', save=False)['predicted_kwh'].iloc[0])
        rows[-1]['predicted_kwh'] = predicted
        previous = max(0.0, predicted)
    return pd.DataFrame(rows)
