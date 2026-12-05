"""GLUE metrics implemented with numpy/sklearn (no network, no `evaluate`)."""

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef


def compute_metrics(metric: str, predictions: np.ndarray, references: np.ndarray) -> dict:
    result = {}
    if metric == "matthews_correlation":
        result["matthews_correlation"] = float(matthews_corrcoef(references, predictions))
    elif metric == "accuracy":
        result["accuracy"] = float(accuracy_score(references, predictions))
    elif metric == "avg_acc_f1":
        result["accuracy"] = float(accuracy_score(references, predictions))
        result["f1"] = float(f1_score(references, predictions, average="binary"))
        result["averaged_scores"] = 0.5 * (result["accuracy"] + result["f1"])
    elif metric == "avg_pearson_spearman":
        result["pearson"] = float(pearsonr(references, predictions)[0])
        result["spearmanr"] = float(spearmanr(references, predictions)[0])
        result["averaged_scores"] = 0.5 * (result["pearson"] + result["spearmanr"])
    else:
        raise ValueError(f"unknown metric {metric}")

    if "averaged_scores" not in result:
        result["averaged_scores"] = float(list(result.values())[0])
    return result


def predictions_from_logits(logits: np.ndarray) -> np.ndarray:
    if logits.ndim == 1:
        return logits
    if logits.shape[1] > 1:
        return logits.argmax(axis=-1)
    return logits.squeeze(-1)
