"""Configuration pytest : chemins, base SQLite temporaire et fixture du modèle Spark ORIGINAL.

Les tests Spark utilisent le modèle de `model/electricity_model` (ou SMARTENERGY_MODEL_PATH). S'il est absent,
ces tests sont ignorés avec un message explicite : copiez d'abord votre PipelineModel (voir README).
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
# Base d'historique isolée : les tests ne touchent jamais à la vraie base de l'utilisateur.
os.environ.setdefault("SMARTENERGY_DB_PATH", str(Path(tempfile.mkdtemp()) / "test_history.db"))

import pytest  # noqa: E402

from utils.helpers import get_model_path  # noqa: E402


@pytest.fixture(scope="session")
def model_bundle():
    from services import spark_service
    if not get_model_path().is_dir():
        pytest.skip("Modèle absent : copiez le PipelineModel dans model/electricity_model (ou SMARTENERGY_MODEL_PATH).")
    return spark_service.get_model_bundle()


@pytest.fixture()
def tmp_db(tmp_path):
    return tmp_path / "history.db"


@pytest.fixture(scope="session")
def project_df():
    from services import analytics_service as an
    from utils.helpers import get_data_path
    df, _ = an.clean_dataframe(an.read_csv_any(get_data_path()))
    return df


VALID_ROW = {"hour": 20, "day_of_week": 2, "month": 7, "temperature": 30.0, "humidity": 55.0,
             "is_weekend": 0, "is_holiday": 0, "previous_consumption": 480.0}
