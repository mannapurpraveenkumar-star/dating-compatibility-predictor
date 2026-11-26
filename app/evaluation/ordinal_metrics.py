"""How close the model's attractiveness scores are to the human ratings.

Attractiveness levels 1-5 are ORDERED: predicting 4 when the truth is 5 is a
smaller mistake than predicting 1. So plain accuracy alone is misleading, and
these measures are reported together (all in NumPy; no extra packages):

  On the continuous scores (the model outputs e.g. 3.43; the truth is the
  raters' average, e.g. 3.27):
    mae            mean absolute error: average distance, in rating points
    rmse           root mean squared error: like MAE, but big misses count more
    pearson        linear correlation with the human averages (-1 to 1)
    spearman       rank correlation: does the model ORDER faces like people do?

  On whole levels 1-5 (both sides rounded to the nearest level):
    exact_accuracy        share predicted at exactly the right level
    within_one_accuracy   share no more than one level off
    quadratic_kappa       agreement beyond chance, with big misses penalised
                          by the squared distance (1 = perfect, 0 = chance)
    macro_f1              F1 per level, averaged so rare levels count equally
    confusion_matrix      rows = true level, columns = predicted level

Example (from the brief): true [5,2,4,3,1], predicted [4,2,1,4,1] gives exact
accuracy 40%, within-one 80%, MAE 1.0 and RMSE 1.48.
"""

from __future__ import annotations

import numpy as np

LEVELS = np.arange(1, 6)          # attractiveness levels 1..5


def to_levels(scores, low: int = 1, high: int = 5) -> np.ndarray:
    """Round continuous scores to whole levels and keep them in range."""
    return np.clip(np.floor(np.asarray(scores, dtype=float) + 0.5), low, high).astype(int)


# ---- continuous scores ------------------------------------------------------
def mae(actual, predicted) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.mean(np.abs(a - p)))


def rmse(actual, predicted) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def pearson(actual, predicted) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    if a.std() == 0 or p.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, p)[0, 1])


def rank_average(values) -> np.ndarray:
    """Ranks 1..n, with tied values sharing the average of their ranks."""
    v = np.asarray(values, float)
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v))
    ranks[order] = np.arange(1, len(v) + 1)
    for value in np.unique(v):
        tied = v == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return ranks


def spearman(actual, predicted) -> float:
    return pearson(rank_average(actual), rank_average(predicted))


# ---- whole levels -------------------------------------------------------------
def exact_accuracy(actual_levels, predicted_levels) -> float:
    a, p = np.asarray(actual_levels), np.asarray(predicted_levels)
    return float(np.mean(a == p))


def within_one_accuracy(actual_levels, predicted_levels) -> float:
    a, p = np.asarray(actual_levels), np.asarray(predicted_levels)
    return float(np.mean(np.abs(a - p) <= 1))


def confusion_matrix(actual_levels, predicted_levels, levels=LEVELS) -> np.ndarray:
    index = {level: i for i, level in enumerate(levels)}
    m = np.zeros((len(levels), len(levels)), dtype=int)
    for a, p in zip(actual_levels, predicted_levels):
        m[index[int(a)], index[int(p)]] += 1
    return m


def quadratic_weighted_kappa(actual_levels, predicted_levels, levels=LEVELS) -> float:
    """Cohen's kappa with quadratic weights (also called QWK).

    kappa = 1 - sum(W * observed) / sum(W * expected), where W[i][j] = (i - j)^2 / (k - 1)^2
    and "expected" is what chance would give with the same totals per level.
    """
    observed = confusion_matrix(actual_levels, predicted_levels, levels).astype(float)
    k = len(levels)
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    weights = (i - j) ** 2 / (k - 1) ** 2
    expected = np.outer(observed.sum(1), observed.sum(0)) / observed.sum()
    denominator = (weights * expected).sum()
    if denominator == 0:
        return 1.0 if (weights * observed).sum() == 0 else 0.0
    return float(1 - (weights * observed).sum() / denominator)


def macro_f1(actual_levels, predicted_levels, levels=LEVELS) -> float:
    """F1 for each level that appears (in truth or prediction), averaged equally."""
    a, p = np.asarray(actual_levels), np.asarray(predicted_levels)
    scores = []
    for level in levels:
        tp = np.sum((a == level) & (p == level))
        fp = np.sum((a != level) & (p == level))
        fn = np.sum((a == level) & (p != level))
        if tp + fp + fn == 0:
            continue                      # level never used: leave it out of the average
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else float("nan")


# ---- everything at once ----------------------------------------------------------
def evaluate(actual_scores, predicted_scores) -> dict:
    """All measures for one set of faces. Inputs are continuous 1-5 scores."""
    a = np.asarray(actual_scores, float)
    p = np.asarray(predicted_scores, float)
    al, pl = to_levels(a), to_levels(p)
    return {
        "n": int(len(a)),
        "mae": mae(a, p),
        "rmse": rmse(a, p),
        "pearson": pearson(a, p),
        "spearman": spearman(a, p),
        "exact_accuracy": exact_accuracy(al, pl),
        "within_one_accuracy": within_one_accuracy(al, pl),
        "quadratic_kappa": quadratic_weighted_kappa(al, pl),
        "macro_f1": macro_f1(al, pl),
        "confusion_matrix": confusion_matrix(al, pl).tolist(),
    }
