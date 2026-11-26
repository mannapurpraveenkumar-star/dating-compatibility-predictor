"""How much the HUMAN raters agree with each other (inter-rater reliability).

Attractiveness has no single correct answer: one person rates a face 3, another
5. Before judging the model against the raters' average, it helps to know how
consistent the raters themselves are. If people barely agree, no model can be
very "accurate".

  icc_2_1   Intraclass correlation ICC(2,1): how well ONE rater's scores agree
            with another's (two-way random effects, absolute agreement).
  icc_2_k   ICC(2,k): how reliable the AVERAGE of all k raters is; this is the
            label the model was trained to predict.
  krippendorff_alpha_ordinal
            Agreement on ordered levels, allowing for chance; works even when
            some raters skipped some faces (missing = NaN).

Rough guide (ICC, Koo & Li 2016): below 0.5 poor, 0.5-0.75 moderate,
0.75-0.9 good, above 0.9 excellent. These are guides, not fixed cut-offs.

Input: a matrix with one row per face and one column per rater; NaN = not rated.
"""

from __future__ import annotations

import numpy as np


def icc(ratings) -> dict:
    """ICC(2,1) and ICC(2,k) (Shrout & Fleiss 1979). Faces with any missing rating are dropped."""
    x = np.asarray(ratings, float)
    x = x[~np.isnan(x).any(axis=1)]
    n, k = x.shape
    if n < 2 or k < 2:
        return {"icc_2_1": float("nan"), "icc_2_k": float("nan"), "faces": int(n), "raters": int(k)}
    grand = x.mean()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()        # between faces
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()        # between raters (some rate higher)
    ss_total = ((x - grand) ** 2).sum()
    ss_error = ss_total - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    icc_single = (ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n)
    icc_average = (ms_rows - ms_error) / (ms_rows + (ms_cols - ms_error) / n)
    return {"icc_2_1": float(icc_single), "icc_2_k": float(icc_average), "faces": int(n), "raters": int(k)}


def krippendorff_alpha_ordinal(ratings, levels=(1, 2, 3, 4, 5)) -> float:
    """Krippendorff's alpha with the ordinal distance (Krippendorff 2011).

    alpha = 1 - observed disagreement / disagreement expected by chance.
    Faces rated by fewer than two raters carry no information and are skipped.
    """
    x = np.asarray(ratings, float)
    levels = list(levels)
    index = {v: i for i, v in enumerate(levels)}
    k = len(levels)
    # counts[u, c]: how many raters gave face u the level c
    counts = np.zeros((x.shape[0], k))
    for c, v in enumerate(levels):
        counts[:, c] = (x == v).sum(axis=1)
    m = counts.sum(axis=1)
    counts, m = counts[m >= 2], m[m >= 2]
    if len(m) == 0:
        return float("nan")
    # coincidence matrix: o[c, d] = sum over faces of pairs (c, d) / (m_u - 1)
    weight = 1.0 / (m - 1)
    o = (counts * weight[:, None]).T @ counts
    o[np.diag_indices(k)] -= (counts * weight[:, None]).sum(axis=0)
    n_c = o.sum(axis=1)
    total = n_c.sum()
    # ordinal distance: how many values lie between c and d, by how often they are used
    delta = np.zeros((k, k))
    for c in range(k):
        for d in range(k):
            lo, hi = min(c, d), max(c, d)
            delta[c, d] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    observed = (o * delta).sum() / total
    expected = (np.outer(n_c, n_c) * delta).sum() / (total * (total - 1))
    if expected == 0:
        return 1.0
    return float(1 - observed / expected)


def interpret_icc(value: float) -> str:
    if np.isnan(value):
        return "not available"
    if value < 0.5:
        return "poor"
    if value < 0.75:
        return "moderate"
    if value < 0.9:
        return "good"
    return "excellent"
