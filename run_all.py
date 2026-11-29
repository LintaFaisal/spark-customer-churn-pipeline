"""End-to-end, reproducible pipeline: python run_all.py [path/to/telco.csv]

Load -> clean -> leakage audit -> split -> EDA -> leak-free preprocessing
-> Spark plan -> majority baseline -> Spark MLlib LogisticRegression -> metrics.
"""
import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    get_spark, load_raw, clean, count_blank_total_charges,
    predictor_columns, write_leakage_audit,
)
from src.preprocess import (  # noqa: E402
    split_train_test, export_split_ids, fit_and_transform,
    CATEGORICAL_COLS, NUMERIC_COLS,
)
from src.eda import make_eda_figures  # noqa: E402
from src.models import (  # noqa: E402
    majority_baseline, train_logistic_regression, roc_auc, accuracy, save_predictions,
)

SEED = 42
DEFAULT_CSV = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RESULTS = ROOT / "results"
EDA_DIR = RESULTS / "eda"


def log(msg):
    print(f"[run_all] {msg}", flush=True)


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    spark = get_spark()

    # 1. Load + clean
    raw_sdf = load_raw(spark, csv_path)
    n_rows, n_cols = raw_sdf.count(), len(raw_sdf.columns)
    log(f"Loaded {n_rows} rows x {n_cols} columns; "
        f"blank TotalCharges: {count_blank_total_charges(raw_sdf)}")
    clean_sdf = clean(raw_sdf)
    assert dict(clean_sdf.dtypes)["TotalCharges"] == "double"

    # 2. Leakage audit
    write_leakage_audit(RESULTS / "leakage_audit.txt")
    assert len(predictor_columns(clean_sdf)) == 19

    # 3. Split (reproducible) + ID export
    train_sdf, test_sdf = split_train_test(clean_sdf, train_frac=0.8, seed=SEED)
    train_n, test_n = train_sdf.count(), test_sdf.count()
    test_share = 100 * test_n / (train_n + test_n)
    overlap = export_split_ids(
        train_sdf, test_sdf, RESULTS / "train_ids.csv", RESULTS / "test_ids.csv"
    )
    log(f"Split: train={train_n}, test={test_n} ({test_share:.1f}% test), overlap={overlap}")
    assert overlap == 0 and 10 <= test_share <= 40

    # 4. EDA (training rows only)
    make_eda_figures(train_sdf, EDA_DIR)
    log("EDA figures saved")

    # 5. Leak-free preprocessing (fit on train only)
    fitted, train_p, test_p = fit_and_transform(train_sdf, test_sdf)
    assert train_p.filter("TotalCharges_imputed is null").count() == 0
    n_features = len(train_p.select("features").first()[0])
    log(f"Pipeline fitted on train only; feature vector length = {n_features}")

    # 6. Spark execution plan (test data, transformed)
    buf = io.StringIO()
    with redirect_stdout(buf):
        test_p.explain(True)
    (RESULTS / "spark_plan.txt").write_text(buf.getvalue(), encoding="utf-8")
    log("Spark plan saved to results/spark_plan.txt")

    # 7. Majority-class baseline
    base_preds, majority, churn_rate = majority_baseline(train_p, test_p)
    save_predictions(base_preds, RESULTS / "preds_baseline.csv")
    base_auc, base_acc = roc_auc(base_preds), accuracy(base_preds)
    log(f"Baseline (always class {majority:.0f}): roc_auc={base_auc:.4f}, accuracy={base_acc:.4f}")

    # 8. Spark MLlib LogisticRegression
    lr_model, lr_preds = train_logistic_regression(train_p, test_p)
    save_predictions(lr_preds, RESULTS / "preds_logreg.csv")
    lr_auc, lr_acc = roc_auc(lr_preds), accuracy(lr_preds)
    log(f"LogisticRegression: roc_auc={lr_auc:.4f}, accuracy={lr_acc:.4f}")

    # 9. Metrics (Member 3 writes results/metrics.csv with bootstrap CIs)
    pd.DataFrame([
        {"model": "majority_baseline", "roc_auc": base_auc, "accuracy": base_acc},
        {"model": "spark_logreg", "roc_auc": lr_auc, "accuracy": lr_acc},
    ]).to_csv(RESULTS / "member2_metrics.csv", index=False)

    # 10. Final output checks
    assert abs(base_auc - 0.5) < 1e-9, "Constant-score baseline must have roc_auc 0.5"
    assert lr_auc > base_auc, "LogisticRegression should beat the baseline"
    assert os.path.getsize(RESULTS / "spark_plan.txt") > 0
    assert len(list(EDA_DIR.glob("*.png"))) >= 3
    log("All checks passed. Outputs are in results/")

    spark.stop()


if __name__ == "__main__":
    main()
