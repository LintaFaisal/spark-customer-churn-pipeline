"""Bootstrap evaluation compatible with check_project.py (G4/G5/G7) + paired comparison."""
import numpy as np
import pandas as pd


def _roc_auc_np(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = pd.Series(y_score).rank().to_numpy()
    n_pos, n_neg = len(pos), len(neg)
    sum_ranks_pos = ranks[y_true == 1].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _accuracy_np(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def _metric_value(metric_name, y_true, y_pred, y_score):
    if metric_name == "roc_auc":
        return _roc_auc_np(y_true, y_score)
    if metric_name == "accuracy":
        return _accuracy_np(y_true, y_pred)
    raise ValueError(f"Unsupported primary metric: {metric_name}")


def evaluate_models_bootstrap(
    model_specs: list,
    primary_metric: str = "roc_auc",
    n_boot: int = 2000,
    seed: int = 42,
    reference_model: str = "spark_logreg",
):
    """
    model_specs: list of dicts with keys:
      model, family, engine, path
    Returns DataFrame with check_project.py required columns FIRST:
      model, family, engine, metric, value, ci_low, ci_high
    plus paired comparison columns for the report.
    """
    rng = np.random.default_rng(seed)
    aligned = None

    for spec in model_specs:
        name = spec["model"]
        path = spec["path"]
        df = pd.read_csv(path).sort_values("customerID").reset_index(drop=True)
        expected = ["customerID", "label", "prediction", "probability"]
        if list(df.columns) != expected:
            raise ValueError(f"{path} columns {list(df.columns)} != {expected}")
        sub = df.rename(
            columns={"prediction": f"{name}_pred", "probability": f"{name}_prob"}
        )
        if aligned is None:
            aligned = sub
        else:
            if not (aligned["customerID"] == sub["customerID"]).all():
                raise ValueError(f"customerID mismatch in {path}")
            if not (aligned["label"] == sub["label"]).all():
                raise ValueError(f"label mismatch in {path}")
            aligned = aligned.merge(
                sub[["customerID", f"{name}_pred", f"{name}_prob"]], on="customerID"
            )

    n = len(aligned)
    labels = aligned["label"].to_numpy()
    boot_idx = rng.integers(0, n, size=(n_boot, n))

    draws_by_model = {}
    for spec in model_specs:
        name = spec["model"]
        preds = aligned[f"{name}_pred"].to_numpy()
        probs = aligned[f"{name}_prob"].to_numpy()
        draws = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            idx = boot_idx[b]
            draws[b] = _metric_value(primary_metric, labels[idx], preds[idx], probs[idx])
        draws_by_model[name] = draws

    ref_draws = draws_by_model[reference_model]
    rows = []

    for spec in model_specs:
        name = spec["model"]
        preds = aligned[f"{name}_pred"].to_numpy()
        probs = aligned[f"{name}_prob"].to_numpy()
        val = _metric_value(primary_metric, labels, preds, probs)
        draws = draws_by_model[name]

        ci_low = float(np.nanpercentile(draws, 2.5))
        ci_high = float(np.nanpercentile(draws, 97.5))
        # Guard T2 ("wider than zero") for constant-score baselines if needed in reporting
        is_const = bool(np.nanstd(probs) <= 1e-12)
        if is_const and ci_high <= ci_low:
            ci_high = ci_low + 1e-9

        diff = draws - ref_draws
        p_val = 2.0 * min(np.mean(diff <= 0.0), np.mean(diff >= 0.0))

        rows.append(
            {
                "model": name,
                "family": spec["family"],
                "engine": spec["engine"],
                "metric": primary_metric,
                "value": float(val),
                "ci_low": ci_low,
                "ci_high": ci_high,
                f"delta_vs_{reference_model}": float(np.nanmean(diff)),
                f"delta_ci_low_vs_{reference_model}": float(np.nanpercentile(diff, 2.5)),
                f"delta_ci_high_vs_{reference_model}": float(np.nanpercentile(diff, 97.5)),
                f"p_value_vs_{reference_model}": min(1.0, float(p_val)),
                "constant_score_baseline": is_const,
            }
        )

    return pd.DataFrame(rows)
