"""Deterministic split + leak-free Spark preprocessing pipeline."""
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler,
)
from pyspark.sql import functions as F

from src.data import ID_COL, TARGET_COL

CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges_imputed"]


def split_train_test(clean_sdf, train_frac=0.8, seed=42):
    """Reproducible ~80/20 split decided by a hash of customerID.

    Unlike randomSplit, the result does not depend on row order or on how Spark
    partitions the data, so a re-run on any machine gives the same split.
    """
    bucket = F.pmod(F.xxhash64(F.lit(seed), F.col(ID_COL)), F.lit(100))
    cut = int(round(train_frac * 100))
    train_sdf = clean_sdf.filter(bucket < cut)
    test_sdf = clean_sdf.filter(bucket >= cut)
    return train_sdf, test_sdf


def export_split_ids(train_sdf, test_sdf, train_path, test_path):
    """Write sorted ID lists and return the number of overlapping IDs (must be 0)."""
    train_ids = train_sdf.select(ID_COL).toPandas().sort_values(ID_COL)
    test_ids = test_sdf.select(ID_COL).toPandas().sort_values(ID_COL)
    train_ids.to_csv(train_path, index=False)
    test_ids.to_csv(test_path, index=False)
    return int(train_ids[ID_COL].isin(test_ids[ID_COL]).sum())


def build_pipeline():
    """Impute -> index -> one-hot -> assemble -> scale (33 stages)."""
    imputer = Imputer(
        inputCols=["TotalCharges"], outputCols=["TotalCharges_imputed"]
    ).setStrategy("median")

    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_index", handleInvalid="keep")
        for c in CATEGORICAL_COLS
    ]
    encoders = [
        OneHotEncoder(inputCol=f"{c}_index", outputCol=f"{c}_ohe")
        for c in CATEGORICAL_COLS
    ]
    assembler = VectorAssembler(
        inputCols=[f"{c}_ohe" for c in CATEGORICAL_COLS] + NUMERIC_COLS,
        outputCol="raw_features",
    )
    scaler = StandardScaler(
        inputCol="raw_features", outputCol="features", withStd=True, withMean=False
    )
    return Pipeline(stages=[imputer] + indexers + encoders + [assembler, scaler])


def add_label(df):
    """Numeric label: Churn == 'Yes' -> 1.0, otherwise 0.0."""
    return df.withColumn("label", F.when(F.col(TARGET_COL) == "Yes", 1.0).otherwise(0.0))


def fit_and_transform(train_sdf, test_sdf):
    """Fit ONLY on train rows, then transform both. Returns (fitted, train_p, test_p)."""
    fitted = build_pipeline().fit(train_sdf)
    train_p = add_label(fitted.transform(train_sdf))
    test_p = add_label(fitted.transform(test_sdf))
    return fitted, train_p, test_p
