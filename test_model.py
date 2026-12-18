
import os
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = (
    r"C:\hadoop\bin" + os.pathsep + os.environ.get("PATH", "")
)
os.environ["hadoop.home.dir"] = r"C:\hadoop"

MODEL_PATH = Path("model/electricity_model")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH.resolve()}")

spark = (
    SparkSession.builder
    .appName("SmartEnergyAI-Test")
    .master("local[*]")
    .getOrCreate()
)

try:
    print("Spark :", spark.version)
    print(
        "Hadoop :",
        spark.sparkContext._jvm.org.apache.hadoop.util.VersionInfo.getVersion()
    )

    model = PipelineModel.load(str(MODEL_PATH.resolve()))

    print("\nSUCCESS : modèle chargé !")
    print("Type :", type(model).__name__)

    print("\nÉtapes du pipeline :")
    for stage in model.stages:
        print(type(stage).__name__)

finally:
    spark.stop()
