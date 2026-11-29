"""Member 2 models: majority-class baseline + Spark MLlib LogisticRegression."""
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from src.data import ID_COL

PRED_COLS = [ID_COL, "label", "prediction", "probability"]


def majority_baseline(train_p, test_p):
    """Always predict the majority class of the TRAINING set (expected: Churn = No).

    The score is a constant (the training churn rate), so roc_auc is 0.5 by design.
    """
    top = train_p.groupBy("label").count().orderBy(F.desc("count")).first()
    majority = float(top["label"])
    churn_rate = float(train_p.agg(F.avg("label")).first()[0])
    preds = (
        test_p.select(ID_COL, "label")
        .withColumn("prediction", F.lit(majority))
        .withColumn("probability", F.lit(churn_rate))
        .select(*PRED_COLS)
    )
    return preds, majority, churn_rate


def train_logistic_regression(train_p, test_p, reg_param=0.01, elastic_net=0.0, max_iter=100):
    """Fit on train rows, score test rows. 'probability' = P(churn = 1) as a plain double."""
    lr = LogisticRegression(
        featuresCol="features", labelCol="label",
        maxIter=max_iter, regParam=reg_param, elasticNetParam=elastic_net,
    )
    model = lr.fit(train_p)
    scored = model.transform(test_p).withColumn(
        "probability", vector_to_array("probability")[1]
    )
    return model, scored.select(*PRED_COLS)


def roc_auc(preds):
    ev = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="probability", metricName="areaUnderROC"
    )
    return float(ev.evaluate(preds))


def accuracy(preds):
    n = preds.count()
    return preds.filter(F.col("prediction") == F.col("label")).count() / n


def save_predictions(preds, path):
    """Same schema for every model so Member 3 can bootstrap them uniformly."""
    preds.toPandas().sort_values(ID_COL).to_csv(path, index=False)
