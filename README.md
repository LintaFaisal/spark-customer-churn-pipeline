# Scalable Customer Churn Prediction Using Apache Spark

**Course:** Tools and Techniques of Data Science

## 1. Project Overview

This project uses Apache Spark to predict customer churn in a telecommunications company using the Telco Customer Churn dataset.

The dataset contains 7,043 customers and 21 columns. The target variable is `Churn`, which indicates whether a customer leaves the company (Yes/No).

The main objective is to develop a reproducible, leak-free machine learning pipeline and compare three approaches:

1. Majority-Class Baseline
2. Spark MLlib Logistic Regression
3. Spark MLlib Random Forest

ROC-AUC is used as the primary evaluation metric.

## 2. Technologies Used

- Python
- Apache Spark (PySpark)
- Spark MLlib
- Pandas and NumPy
- Matplotlib and Seaborn
- Tableau Desktop Public Edition

## 3. Dataset

**Dataset:** Telco Customer Churn

**Source:** [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

- Total records: 7,043
- Total columns: 21
- Target variable: Churn
- Missing values: 11 blank values in `TotalCharges`

The blank `TotalCharges` values are converted to null and handled through median imputation inside the Spark preprocessing pipeline.

## 4. Project Structure

```text
spark-customer-churn-pipeline/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── preprocess.py
│   ├── eda.py
│   ├── eda_and_split.py
│   ├── models.py
│   ├── models_3.py
│   └── evaluate.py
│
├── results/
│   ├── eda/
│   ├── leakage_audit.txt
│   ├── train_ids.csv
│   ├── test_ids.csv
│   ├── spark_plan.txt
│   ├── preds_baseline.csv
│   ├── preds_logreg.csv
│   ├── preds_rf.csv
│   ├── member2_metrics.csv
│   └── metrics.csv
│
├── project.json
├── run_all.py
├── requirements.txt
├── README.md
├── Customer_Churn_report.pdf
└── churn_dashboard.twbx
```

## 5. Data Preparation and Preprocessing

The project follows a leak-free preprocessing approach.

Main steps:

1. Load and inspect the original dataset.
2. Convert blank `TotalCharges` values into null values.
3. Convert `TotalCharges` into numeric format.
4. Exclude `customerID` and `Churn` from the predictor features.
5. Create a reproducible hash-based 80/20 train/test split using seed 42.
6. Generate three EDA visualizations using training data only.
7. Apply median imputation, categorical encoding and feature scaling.

The preprocessing pipeline contains 33 stages and produces 45 numerical features.

All preprocessing stages are fitted exclusively on the training data to prevent data leakage.

**Final split:**
- Training customers: 5,612
- Testing customers: 1,431
- Overlapping customer IDs: 0

## 6. Machine Learning Models

### A. Majority-Class Baseline

The baseline predicts the majority class (No Churn) for every customer. It provides a reference for evaluating the machine learning models.

### B. Logistic Regression

Spark MLlib Logistic Regression is used as the primary linear classification model.

Configuration:
- maxIter = 100
- regParam = 0.01
- elasticNetParam = 0

### C. Random Forest

Spark MLlib Random Forest is implemented as an alternative non-linear ensemble model.

Configuration:
- numTrees = 100
- maxDepth = 6
- seed = 42

Both machine learning models use the same training and testing datasets.

## 7. Model Evaluation

The models are evaluated using:

- ROC-AUC
- Accuracy
- 95% Bootstrap Confidence Intervals
- Paired Bootstrap Comparison

The evaluation module performs 2,000 paired bootstrap resamples using seed 42.

### Test Set Results

| Model | ROC-AUC | Accuracy |
|---|---:|---:|
| Majority Baseline | 0.5000 | 0.7407 |
| Logistic Regression | 0.8477 | 0.8113 |
| Random Forest | 0.8484 | 0.8064 |

### Bootstrap Results

| Model | 95% ROC-AUC Confidence Interval |
|---|---|
| Logistic Regression | [0.8257, 0.8694] |
| Random Forest | [0.8272, 0.8698] |

The paired bootstrap comparison gives a p-value of 0.845 for Random Forest against Logistic Regression.

Both models perform substantially better than the majority-class baseline. However, no statistically significant difference was detected between Logistic Regression and Random Forest.

## 8. Running the Project

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Check Dataset Location

Make sure the dataset is available at:

```text
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### Step 3: Execute the Complete Pipeline

Run:

```bash
python run_all.py
```

Alternatively, provide a custom dataset path:

```bash
python run_all.py path/to/dataset.csv
```

The script automatically performs data loading, cleaning, preprocessing, EDA, model training, prediction, bootstrap evaluation and final verification.

The project was executed using Apache Spark in local mode on Google Colab.

## 9. Generated Outputs

All generated files are saved in the `results/` directory.

| File | Description |
|---|---|
| leakage_audit.txt | Predictor and leakage audit |
| train_ids.csv | Training customer IDs |
| test_ids.csv | Testing customer IDs |
| spark_plan.txt | Spark logical and physical execution plan |
| preds_baseline.csv | Baseline predictions |
| preds_logreg.csv | Logistic Regression predictions |
| preds_rf.csv | Random Forest predictions |
| member2_metrics.csv | Baseline and Logistic Regression metrics |
| metrics.csv | Combined model metrics and bootstrap results |
| eda/ | Three exploratory data analysis charts |

## 10. Tableau Dashboard

The project includes an interactive Tableau dashboard (`churn_dashboard.twbx`) presenting:

- ROC-AUC comparison between the three models.
- Model performance scorecard.
- Predicted churn probability distribution.
- Actual customer churn outcomes.

The dashboard provides a visual comparison of model performance and predicted customer churn probabilities.

## 11. Limitations

- Models were evaluated using a single train/test split without cross-validation.
- Hyperparameters were not optimized using grid search.
- Class imbalance was not addressed through resampling or class weighting.
- The default 0.5 classification threshold resulted in relatively low Random Forest recall.
- Spark execution was performed in local mode rather than on a distributed cluster.
- Logistic Regression may not capture all complex non-linear relationships.

## 12. Team Contributions

| Member | Main Responsibilities |
|---|---|
| Amina Tahir (582872) | Data cleaning, EDA, leakage audit and preprocessing pipeline |
| Simrah (581512) | Majority baseline, Logistic Regression, Spark execution plan and pipeline automation |
| Linta Faisal (582493) | Random Forest, bootstrap evaluation, statistical comparison and Tableau dashboard |

---

**Project:** Scalable Customer Churn Prediction Using Apache Spark

**Course:** Tools and Techniques of Data Science
