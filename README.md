# spark-customer-churn-pipeline

Scalable customer churn prediction with Apache Spark (**Tools and Techniques of Data Science**, end-semester project; Group 1 collaboration by Amina Tahir, Simrah, and Linta Faisal).

Predicts whether a telecom customer will leave (`Churn`: Yes/No) using the Telco Customer Churn dataset (7,043 customers, 21 columns). The pipeline cleans the data, applies a deterministic hash-based train/test split (5,612 train / 1,431 test, 0 overlapping IDs), fits a 33-stage leak-free PySpark preprocessing pipeline (45 scaled features) on training rows only, compares a majority-class baseline against Spark MLlib `LogisticRegression` and `RandomForestClassifier`, and runs paired non-parametric bootstrap evaluation.

## Team & Responsibilities

- **Member 1 — Amina Tahir** (CMS ID: 582872): Data loading/cleaning, leakage audit, training-only EDA, and 33-stage PySpark preprocessing pipeline.
- **Member 2 — Simrah** (CMS ID: 581512): Reproducible `customerID` hash split, majority-class baseline, Spark `LogisticRegression`, Spark execution plan export, and `run_all.py` automation.
- **Member 3 — Linta Faisal** (CMS ID: 582493): Alternative non-linear model (`spark_rf`), paired bootstrap statistical evaluation (`src/evaluate.py`), and Tableau evaluation dashboard (`churn_dashboard.twbx`).

## Project structure

```text
run_all.py                 runs the end-to-end pipeline and gate checks
requirements.txt           Python package dependencies
churn_dashboard.twbx       Tableau Desktop Public workbook (submit via LMS / local demo)
data/
  WA_Fn-UseC_-Telco-Customer-Churn.csv
src/
  data.py                  loading, cleaning, TotalCharges cast, leakage audit
  preprocess.py            hash-based train/test split and 33-stage Spark pipeline
  eda.py                   training-only EDA chart generation (3 charts)
  models.py                majority baseline and Spark LogisticRegression
  models_3.py              Spark RandomForestClassifier (spark_rf)
  evaluate.py              paired bootstrap evaluation & statistical comparison
results/                   generated outputs (created by pipeline scripts)
  eda/                     3 training-set EDA charts
```

## How to run

1. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Place the dataset at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

3. Run the core pipeline:

   ```bash
   python run_all.py
   ```

In Google Colab, upload the project folder, then run:

```python
!pip install -q pyspark pandas matplotlib seaborn
!python run_all.py
```

4. Run Member 3's alternative model and paired bootstrap evaluation (2,000 resamples, `seed=42`) after generating the baseline/LogReg predictions:

   ```bash
   python -m src.models_3
   python -m src.evaluate
   ```

## What `run_all.py` does

1. Loads the raw CSV (7,043 rows, 21 columns) and converts the 11 blank `TotalCharges` strings to nulls for pipeline imputation.
2. Generates `results/leakage_audit.txt` (excludes `customerID` and `Churn`; retains 19 predictors: 15 categorical, 4 numeric).
3. Splits the dataset via a deterministic hash on `customerID` (`seed=42`) into 5,612 train (79.70%) and 1,431 test (20.30%) rows with zero overlap.
4. Generates 3 EDA charts strictly from the training split (`results/eda/`).
5. Fits the 33-stage Spark preprocessing pipeline (`Imputer` median, 15 `StringIndexer`, 15 `OneHotEncoder`, `VectorAssembler` -> 45 dims, sparse-safe `StandardScaler`) on training rows only.
6. Exports the Spark logical/physical plan to `results/spark_plan.txt` with `spark.sql.debug.maxToStringFields=500`.
7. Trains and scores the majority-class baseline and Spark MLlib `LogisticRegression` (`maxIter=100`, `regParam=0.01`, `elasticNetParam=0`).
8. Saves predictions, split IDs, and metrics, then executes automated gate checks.

## Outputs (`results/`)

- `leakage_audit.txt`: verification that no post-churn information is used
- `train_ids.csv`, `test_ids.csv`: disjoint customer ID lists per split
- `eda/`: `fig1_churn_by_contract.png`, `fig2_tenure_by_churn.png`, `fig3_monthly_charges_by_churn.png`
- `spark_plan.txt`: complete Spark execution plan
- `preds_baseline.csv`, `preds_logreg.csv`, `preds_rf.csv`: predictions (`customerID`, `label`, `prediction`, `probability`)
- `member2_metrics.csv`: baseline and `LogisticRegression` `roc_auc` and accuracy
- `metrics.csv`: consolidated model metrics and paired bootstrap statistics

## Results (test set, $n = 1,431$; 2,000 paired bootstrap draws)

| Model | Family | ROC-AUC | 95% CI | $\Delta$ vs. LogReg | 95% CI | $p$-value | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| `majority_baseline` | baseline | 0.500000 | [0.500000, 0.500000] | -0.347818 | [-0.369389, -0.325728] | 0.000 | 0.7407 |
| `spark_logreg` | linear | 0.847664 | [0.825728, 0.869389] | 0.000000 | [0.000000, 0.000000] | 1.000 | 0.8113 |
| `spark_rf` | tree ensemble | 0.848406 | [0.827178, 0.869811] | +0.000714 | [-0.005924, +0.007609] | 0.845 | 0.8064 |

- Both Spark models substantially outperform the majority baseline on ranking (`roc_auc` ~0.85 vs. 0.5000).
- `spark_rf` (`numTrees=100`, `maxDepth=6`, `seed=42`) ties `spark_logreg` statistically ($p = 0.845$, 95% paired CI spans zero).
- At the default 0.5 threshold against 371 actual churners (25.93%), `spark_rf` achieves precision 0.7061, recall 0.4340, and F1 0.5376 (`TP=161`, `TN=993`, `FP=67`, `FN=210`).

## Limitations & Notes

- Single deterministic hash split (no $k$-fold cross-validation or hyperparameter grid search).
- Executed in Spark local mode (`local[*]`) rather than a multi-node cluster.
- Default 0.5 probability cutoff is not cost-tuned for class imbalance (~26% churn); lowering the threshold can improve retention recall.
- Keep `churn_dashboard.twbx` excluded from Git via `.gitignore` if large/bundled.

## Repository

https://github.com/LintaFaisal/spark-customer-churn-pipeline
