"""Service Spark : Java, SparkSession unique, chargement et vérification du PipelineModel existant.

Règles du projet :
  * le modèle est UNIQUEMENT chargé depuis le dossier sauvegardé (PipelineModel.load) ;
  * aucun entraînement, aucun VectorAssembler reconstruit, aucune prédiction simulée ;
  * une seule SparkSession est créée et réutilisée.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from utils.helpers import get_model_path, safe_message
from utils.validators import FEATURE_COLS, INT_FEATURES, validate_dataframe

log = logging.getLogger("smartenergy.spark")

MIN_JAVA_MAJOR = 17  # Spark 4.x : Java 17 ou 21


# ----------------------------------------------------------------------------- erreurs
class SparkServiceError(Exception):
    """Erreur de base du service Spark (message destiné à l'utilisateur, sans chemin interne)."""


class JavaNotFoundError(SparkServiceError):
    pass


class ModelNotFoundError(SparkServiceError):
    pass


class ModelIncompatibleError(SparkServiceError):
    pass


class ModelLoadError(SparkServiceError):
    pass


# ----------------------------------------------------------------------------- Java
_java_info: dict | None = None


def _java_exe(home: Path) -> Path:
    return home / "bin" / ("java.exe" if os.name == "nt" else "java")


def find_java_home() -> Path | None:
    """JAVA_HOME s'il est valide, sinon déduit de l'exécutable `java` du PATH (ou de macOS java_home)."""
    env_home = os.environ.get("JAVA_HOME")
    if env_home and _java_exe(Path(env_home)).exists():
        return Path(env_home)
    exe = shutil.which("java")
    if exe:
        home = Path(exe).resolve().parent.parent
        if _java_exe(home).exists():
            return home
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["/usr/libexec/java_home", "-v", "17+"], capture_output=True,
                                 text=True, timeout=10).stdout.strip()
            if out and _java_exe(Path(out)).exists():
                return Path(out)
        except Exception:  # pragma: no cover
            pass
    return None


def java_major_version(home: Path) -> int:
    proc = subprocess.run([str(_java_exe(home)), "-version"], capture_output=True, text=True, timeout=20)
    text = proc.stderr or proc.stdout
    match = re.search(r'version "(\d+)(?:\.(\d+))?', text)
    if not match:
        raise JavaNotFoundError("Impossible de déterminer la version de Java (sortie de `java -version` illisible).")
    major = int(match.group(1))
    return int(match.group(2)) if major == 1 and match.group(2) else major  # « 1.8 » -> 8


def _hadoop_native_version() -> str:
    """Déduit la version Hadoop embarquée dans les JARs PySpark, si disponible."""
    try:
        import pyspark
        jars_dir = Path(pyspark.__file__).resolve().parent / "jars"
        candidates = list(jars_dir.glob("hadoop-client-api-*.jar"))
        if candidates:
            match = re.search(r"hadoop-client-api-(.+)\.jar$", candidates[0].name)
            if match:
                return match.group(1)
    except Exception:
        pass
    return "la version Hadoop embarquée avec PySpark"


def ensure_windows_hadoop() -> dict:
    """Configure et vérifie les binaires natifs Hadoop requis par certains accès fichiers sous Windows."""
    if os.name != "nt":
        return {"required": False, "configured": False}

    configured_home = os.environ.get("HADOOP_HOME", "").strip()
    if not configured_home:
        raise SparkServiceError(
            "Configuration Hadoop Windows manquante : HADOOP_HOME n'est pas défini. "
            "Installez les binaires Windows Hadoop compatibles avec "
            f"{_hadoop_native_version()}, puis définissez HADOOP_HOME vers leur dossier racine. "
            "Le sous-dossier bin doit contenir winutils.exe et hadoop.dll. "
            "Voir README.md, section « Correction Windows NativeIO »."
        )

    home = Path(configured_home).expanduser().resolve()
    bin_dir = home / "bin"
    missing = [name for name in ("winutils.exe", "hadoop.dll") if not (bin_dir / name).is_file()]
    if missing:
        raise SparkServiceError(
            f"Binaires Hadoop Windows incomplets dans HADOOP_HOME : {', '.join(missing)}. "
            f"Version attendue : {_hadoop_native_version()}. "
            "Placez les deux fichiers compatibles dans le sous-dossier bin, puis relancez le terminal."
        )

    # Ces variables doivent être présentes avant le démarrage de la JVM PySpark.
    os.environ["HADOOP_HOME"] = str(home)
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    return {"required": True, "configured": True, "home": str(home),
            "native_version_expected": _hadoop_native_version()}


def ensure_java() -> dict:
    """Configure JAVA_HOME / PATH et vérifie la version (>= 17). Résultat mis en cache."""
    global _java_info
    if _java_info is not None:
        return _java_info
    home = find_java_home()
    if home is None:
        raise JavaNotFoundError(
            "Java est introuvable. Installez un JDK 17 ou 21 puis définissez JAVA_HOME "
            "(voir README, section « Installation de Java »).")
    major = java_major_version(home)
    if major < MIN_JAVA_MAJOR:
        raise JavaNotFoundError(
            f"Java {major} détecté : Spark 4.x requiert Java {MIN_JAVA_MAJOR} ou supérieur (17 ou 21 recommandé).")
    os.environ["JAVA_HOME"] = str(home)
    os.environ["PATH"] = str(home / "bin") + os.pathsep + os.environ.get("PATH", "")
    _java_info = {"major": major, "configured": True}
    return _java_info


# ----------------------------------------------------------------------------- SparkSession
_spark = None
_spark_lock = threading.Lock()


def get_spark():
    """Renvoie l'unique SparkSession (créée au premier appel, puis réutilisée)."""
    global _spark
    with _spark_lock:
        if _spark is not None:
            try:
                if not _spark.sparkContext._jsc.sc().isStopped():
                    return _spark
            except Exception:  # session invalide -> on en recrée une
                _spark = None
        ensure_java()
        ensure_windows_hadoop()  # avant le démarrage de la JVM
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        try:
            from pyspark.sql import SparkSession
            _spark = (SparkSession.builder
                      .appName("SmartEnergyAI")
                      .master("local[2]")
                      .config("spark.ui.enabled", "false")
                      .config("spark.driver.bindAddress", "127.0.0.1")
                      .config("spark.driver.host", "127.0.0.1")
                      .config("spark.sql.shuffle.partitions", "4")
                      .config("spark.sql.execution.arrow.pyspark.enabled", "false")
                      .getOrCreate())
            _spark.sparkContext.setLogLevel("ERROR")
        except Exception as exc:
            log.exception("Échec d'initialisation de Spark")
            raise SparkServiceError(f"Spark n'a pas pu démarrer : {safe_message(exc)[:300]}") from exc
        return _spark


def stop_spark() -> None:
    global _spark
    with _spark_lock:
        if _spark is not None:
            _spark.stop()
            _spark = None


# ----------------------------------------------------------------------------- inspection du dossier modèle
def _read_metadata(folder: Path) -> dict:
    """Lit le JSON `metadata/part-00000` d'un PipelineModel ou d'une de ses étapes."""
    if not folder.is_dir():
        raise ModelIncompatibleError(f"Dossier de métadonnées absent : {folder.parent.name}/{folder.name}")
    parts = sorted(p for p in folder.iterdir()
                   if p.is_file() and not p.name.startswith((".", "_")) and not p.name.endswith(".crc"))
    if not parts:
        raise ModelIncompatibleError(f"Métadonnées vides dans {folder.parent.name}/{folder.name}")
    try:
        return json.loads(parts[0].read_text(encoding="utf-8").strip().splitlines()[0])
    except Exception as exc:
        raise ModelIncompatibleError(f"Métadonnées illisibles ({folder.parent.name}) : {exc}") from exc


def _version_tuple(text: str) -> tuple[int, int, int]:
    nums = [int(n) for n in re.findall(r"\d+", text)[:3]]
    return tuple(nums + [0] * (3 - len(nums)))  # type: ignore[return-value]


def inspect_model_dir(path: Path | str | None = None) -> dict:
    """Vérifie l'existence du dossier, de metadata/ et stages/, et lit les métadonnées (sans Spark)."""
    path = Path(path) if path else get_model_path()
    if not path.is_dir():
        raise ModelNotFoundError(
            "Modèle introuvable : le dossier « model/electricity_model » n'existe pas. "
            "Copiez-y le PipelineModel sauvegardé depuis Colab (voir README).")
    for sub in ("metadata", "stages"):
        if not (path / sub).is_dir():
            raise ModelIncompatibleError(f"Structure du modèle invalide : le sous-dossier « {sub}/ » est absent.")
    meta = _read_metadata(path / "metadata")
    stage_dirs = sorted((d for d in (path / "stages").iterdir() if d.is_dir()),
                        key=lambda d: int(d.name.split("_")[0]) if d.name.split("_")[0].isdigit() else 999)
    if len(stage_dirs) < 2:
        raise ModelIncompatibleError("Le PipelineModel doit contenir au moins 2 étapes (VectorAssembler + modèle).")
    stages = [_read_metadata(d / "metadata") for d in stage_dirs]
    return {"pipeline": meta, "stages": stages,
            "saved_spark_version": meta.get("sparkVersion", "inconnue"),
            "saved_at": _ms_to_iso(meta.get("timestamp"))}


def _ms_to_iso(ms) -> str:
    try:
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return "inconnue"


def verify_pipeline_structure(info: dict) -> None:
    """Vérifie que l'étape 0 est un VectorAssembler avec EXACTEMENT les 8 variables, dans l'ordre."""
    first, last = info["stages"][0], info["stages"][-1]
    if not str(first.get("class", "")).endswith("VectorAssembler"):
        raise ModelIncompatibleError("La première étape du pipeline n'est pas un VectorAssembler.")
    input_cols = first.get("paramMap", {}).get("inputCols")
    if input_cols != FEATURE_COLS:
        raise ModelIncompatibleError(
            "Variables du modèle différentes de celles attendues. "
            f"Attendu : {FEATURE_COLS} ; trouvé dans le modèle : {input_cols}.")
    out_col = first.get("paramMap", {}).get("outputCol")
    last_features = last.get("paramMap", {}).get("featuresCol", "features")
    if out_col != last_features:
        raise ModelIncompatibleError("La colonne produite par le VectorAssembler ne correspond pas au modèle final.")
    if "Regress" not in str(last.get("class", "")):
        raise ModelIncompatibleError("La dernière étape du pipeline n'est pas un modèle de régression.")


def check_compatibility(info: dict) -> list[str]:
    """Compare la version de Spark ayant sauvegardé le modèle à celle installée. Renvoie des avertissements."""
    import pyspark
    saved = _version_tuple(info["saved_spark_version"])
    runtime = _version_tuple(pyspark.__version__)
    warnings = []
    if saved[0] != runtime[0]:
        raise ModelIncompatibleError(
            f"Version majeure de Spark incompatible : modèle sauvegardé avec {info['saved_spark_version']}, "
            f"PySpark installé : {pyspark.__version__}. Installez pyspark=={info['saved_spark_version']}.")
    if runtime[:2] < saved[:2]:
        raise ModelIncompatibleError(
            f"PySpark {pyspark.__version__} est plus ancien que la version ayant sauvegardé le modèle "
            f"({info['saved_spark_version']}). Installez pyspark=={info['saved_spark_version']}.")
    if runtime != saved:
        warnings.append(f"Version de Spark différente (modèle : {info['saved_spark_version']}, "
                        f"exécution : {pyspark.__version__}) ; compatible mais pyspark=={info['saved_spark_version']} "
                        "est recommandé.")
    return warnings


# ----------------------------------------------------------------------------- prédiction
def expected_schema():
    from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType
    fields = [StructField("_row_id", IntegerType(), False)]
    for col in FEATURE_COLS:
        fields.append(StructField(col, IntegerType() if col in INT_FEATURES else DoubleType(), False))
    return StructType(fields)


def predict(model, features: pd.DataFrame) -> np.ndarray:
    """Prédictions du PipelineModel pour les lignes de `features` (8 colonnes), dans le même ordre.

    Le DataFrame Spark est créé avec un schéma explicite (entiers / doubles) ; le VectorAssembler
    contenu dans le pipeline sauvegardé construit lui-même le vecteur de variables.
    """
    clean = validate_dataframe(features)           # colonnes, types et plages vérifiés
    spark = get_spark()
    schema = expected_schema()
    columns = [clean[c].tolist() for c in FEATURE_COLS]  # int / float natifs Python
    rows = list(zip(range(len(clean)), *columns))
    try:
        sdf = spark.createDataFrame(rows, schema=schema)
        types = {f.name: f.dataType.simpleString() for f in sdf.schema.fields}
        for col in FEATURE_COLS:
            expected = "int" if col in INT_FEATURES else "double"
            if types.get(col) != expected:
                raise SparkServiceError(f"Type Spark inattendu pour {col} : {types.get(col)} (attendu {expected}).")
        result = model.transform(sdf).select("_row_id", "prediction").collect()
    except SparkServiceError:
        raise
    except Exception as exc:
        log.exception("Erreur Spark pendant la prédiction")
        raise SparkServiceError(f"Erreur Spark pendant la prédiction : {safe_message(exc)[:300]}") from exc
    if len(result) != len(clean):
        raise SparkServiceError("Le nombre de prédictions ne correspond pas au nombre de lignes.")
    out = np.empty(len(clean), dtype="float64")
    for row in result:
        out[row[0]] = row[1]
    if not np.isfinite(out).all():
        raise SparkServiceError("Le modèle a renvoyé des valeurs non finies.")
    return out


# ----------------------------------------------------------------------------- chargement + auto-test
SELF_TEST_ROW = {"hour": 20, "day_of_week": 2, "month": 7, "temperature": 30.0, "humidity": 55.0,
                 "is_weekend": 0, "is_holiday": 0, "previous_consumption": 480.0}


@dataclass
class ModelBundle:
    model: object
    model_class: str
    model_uid: str
    saved_spark_version: str
    runtime_spark_version: str
    saved_at: str
    java_major: int
    path_display: str = "model/electricity_model"
    warnings: list[str] = field(default_factory=list)
    self_test_kwh: float | None = None
    loaded_at: str = ""

    @property
    def version_label(self) -> str:
        return f"{self.model_class} · Spark {self.saved_spark_version} · sauvegardé le {self.saved_at}"


_bundle: ModelBundle | None = None
_bundle_key: str | None = None
_bundle_lock = threading.Lock()


def load_model(path: Path | str | None = None) -> ModelBundle:
    """Vérifie tout puis charge le PipelineModel avec PipelineModel.load(). Lève une erreur explicite sinon."""
    path = Path(path) if path else get_model_path()
    java = ensure_java()                                   # 4) Java
    info = inspect_model_dir(path)                         # 1-2) dossier, metadata/, stages/
    verify_pipeline_structure(info)                        # variables + ordre exact
    warnings = check_compatibility(info)                   # 3) version de Spark
    import pyspark
    from pyspark.ml import PipelineModel
    get_spark()
    try:
        model = PipelineModel.load(str(path))              # 5) chargement réel du modèle sauvegardé
    except Exception as exc:
        log.exception("Échec de PipelineModel.load")
        raise ModelLoadError(f"Le PipelineModel n'a pas pu être chargé : {safe_message(exc)[:300]}") from exc
    last = info["stages"][-1]
    bundle = ModelBundle(
        model=model,
        model_class=str(last.get("class", "")).split(".")[-1],
        model_uid=str(last.get("uid", "")),
        saved_spark_version=info["saved_spark_version"],
        runtime_spark_version=pyspark.__version__,
        saved_at=info["saved_at"],
        java_major=java["major"],
        warnings=warnings,
        loaded_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    try:                                                    # 6) prédiction réelle sur une ligne de test
        bundle.self_test_kwh = float(predict(model, pd.DataFrame([SELF_TEST_ROW]))[0])
    except Exception as exc:
        raise ModelLoadError(f"Le modèle est chargé mais la prédiction de test a échoué : {safe_message(exc)[:300]}") from exc
    return bundle


def get_model_bundle(path: Path | str | None = None, force: bool = False) -> ModelBundle:
    """Modèle chargé une seule fois (singleton par chemin)."""
    global _bundle, _bundle_key
    key = str(Path(path) if path else get_model_path())
    with _bundle_lock:
        if force or _bundle is None or _bundle_key != key:
            _bundle = load_model(path)
            _bundle_key = key
        return _bundle


def get_runtime_diagnostics() -> dict:
    """Diagnostic non destructif Java/Python/PySpark/Hadoop pour l'écran À propos."""
    result = {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "java_home": os.environ.get("JAVA_HOME", ""),
        "hadoop_home": os.environ.get("HADOOP_HOME", ""),
    }
    try:
        import pyspark
        result["pyspark"] = pyspark.__version__
        result["hadoop_native_expected"] = _hadoop_native_version()
    except Exception as exc:
        result["pyspark_error"] = safe_message(exc)
    if os.name == "nt":
        home = Path(result["hadoop_home"]).expanduser() if result["hadoop_home"] else None
        result["winutils_found"] = bool(home and (home / "bin" / "winutils.exe").is_file())
        result["hadoop_dll_found"] = bool(home and (home / "bin" / "hadoop.dll").is_file())
    return result
