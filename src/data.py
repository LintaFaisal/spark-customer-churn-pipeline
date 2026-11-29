"""Data loading, cleaning and leakage audit (Member 1 logic, packaged for run_all.py)."""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

ID_COL = "customerID"
TARGET_COL = "Churn"


def get_spark(app_name="telco-churn"):
    """Local SparkSession using all CPU cores."""
    spark = (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.debug.maxToStringFields", "500")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_raw(spark, csv_path):
    return spark.read.csv(str(csv_path), header=True, inferSchema=True)


def count_blank_total_charges(raw_sdf):
    return raw_sdf.filter(F.trim(F.col("TotalCharges").cast("string")) == "").count()


def clean(raw_sdf):
    """Blank TotalCharges -> null, then cast to double.

    The nulls are NOT imputed here: the Imputer inside the pipeline learns the
    median from the training rows only (no leakage).
    """
    tc = F.col("TotalCharges")
    valid = F.when(F.trim(tc.cast("string")) != "", tc).otherwise(None)
    return raw_sdf.withColumn("TotalCharges", valid.cast("double"))


def predictor_columns(clean_sdf):
    return [c for c in clean_sdf.columns if c not in (ID_COL, TARGET_COL)]


LEAKAGE_NOTE = """TARGET & FEATURE LEAKAGE AUDIT
All 21 columns in data/WA_Fn-UseC_-Telco-Customer-Churn.csv were inspected.
'customerID' (unique identifier) and 'Churn' (post-outcome target label) are strictly excluded from input features.
All remaining 19 predictors (demographics, phone/internet services, contract type, payment method, tenure, and monthly/total charges) represent active pre-churn customer states recorded before any cancellation decision.
Zero post-churn leakage features exist in the predictor set.
"""


def write_leakage_audit(path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(LEAKAGE_NOTE)