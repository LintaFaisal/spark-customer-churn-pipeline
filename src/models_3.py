"""Member 3 models: alternative model family (Spark MLlib Random Forest)."""
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.functions import vector_to_array

from src.models import PRED_COLS


def train_random_forest(train_p, test_p, num_trees=100, max_depth=6, seed=42):
    """Fit a Spark RandomForestClassifier on train_p and score test_p."""
    rf = RandomForestClassifier(
        featuresCol="features",
        labelCol="label",
        numTrees=num_trees,
        maxDepth=max_depth,
        seed=seed,
    )
    model = rf.fit(train_p)
    scored = model.transform(test_p).withColumn(
        "probability", vector_to_array("probability")[1]
    )
    return model, scored.select(*PRED_COLS)
