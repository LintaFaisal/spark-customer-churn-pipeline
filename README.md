# spark-customer-churn-pipeline

Scalable customer churn prediction with Apache Spark (Tools and Techniques of Data Science, end-semester project).

We predict whether a telecom customer will leave (`Churn`: Yes/No) using the Telco Customer Churn dataset (7,043 customers, 21 columns). The pipeline cleans the data, splits it into train and test sets, prepares the features using the training rows only (no data leakage), and compares a baseline against Spark MLlib models using roc_auc.

## Project structure

```
run_all.py            runs the whole project from start to finish
requirements.txt      packages to install
data/                 Telco Customer Churn CSV
src/
  data.py             loading, cleaning, leakage audit
  preprocess.py       train/test split and Spark preprocessing pipeline
  eda.py              the 3 EDA charts
  models.py           majority baseline and Spark LogisticRegression
results/              all outputs (created by run_all.py)
```

## How to run

1. Install the packages:

       pip install -r requirements.txt

2. Make sure the dataset is at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

3. Run everything:

       python run_all.py

In Google Colab, upload the project folder, then run `!pip install -q pyspark pandas matplotlib seaborn` followed by `!python run_all.py`.

## What run_all.py does

1. Loads the data and fixes the 11 blank `TotalCharges` values.
2. Writes the leakage audit.
3. Splits the data about 80/20. The split is fixed, so every run gives the same train and test customers.
4. Draws 3 EDA charts from the training data only.
5. Fits the preprocessing pipeline (imputing, encoding, scaling) on the training data only.
6. Saves the Spark execution plan.
7. Runs the majority-class baseline and the Spark MLlib LogisticRegression.
8. Saves predictions and metrics.

## Outputs (in results/)

- `leakage_audit.txt`: check that no post-churn information is used
- `train_ids.csv`, `test_ids.csv`: customers in each split (no overlap)
- `eda/`: the 3 EDA charts
- `spark_plan.txt`: Spark execution plan
- `preds_baseline.csv`, `preds_logreg.csv`: predictions (customerID, label, prediction, probability)
- `member2_metrics.csv`: roc_auc and accuracy for the baseline and LogisticRegression

## Results (test set, 1,431 customers)

| Model | roc_auc | Accuracy |
|---|---|---|
| Majority baseline | 0.5000 | 0.7407 |
| Spark LogisticRegression | 0.8477 | 0.8113 |# spark-customer-churn-pipeline
