"""Significance tests (MVP-5, issue #9): exact McNemar, corrected resampled t-test
(Nadeau & Bengio, 2003), paired t-test, Wilcoxon, Welch t-test and Bonferroni correction."""
from __future__ import annotations

import numpy as np
from scipy import stats


def mcnemar_exact(y_true, pred_a, pred_b) -> float:
    """Exact (binomial) McNemar test on the discordant pairs."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_right, b_right = pred_a == y_true, pred_b == y_true
    n01 = int(np.sum(a_right & ~b_right))
    n10 = int(np.sum(~a_right & b_right))
    if n01 + n10 == 0:
        return 1.0
    return float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)


def corrected_resampled_ttest(scores_a, scores_b, n_train: int, n_test: int) -> float:
    """Two-sided corrected resampled t-test: variance inflated by (1/k + n_test/n_train)."""
    d = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return float(2 * stats.t.sf(abs(t), df=k - 1))


def paired_ttest(scores_a, scores_b) -> float:
    d = np.asarray(scores_a) - np.asarray(scores_b)
    if np.var(d, ddof=1) == 0:
        return 1.0 if d.mean() == 0 else 0.0
    return float(stats.ttest_rel(scores_a, scores_b).pvalue)


def wilcoxon(scores_a, scores_b) -> float:
    """With 5 pairs the smallest possible two-sided p-value is 0.0625."""
    d = np.asarray(scores_a) - np.asarray(scores_b)
    if np.all(d == 0):
        return 1.0
    return float(stats.wilcoxon(scores_a, scores_b).pvalue)


def welch_greater(sample_a, sample_b) -> float:
    """One-sided Welch t-test, H1: mean(a) > mean(b). Used for training time (H1_2)."""
    return float(stats.ttest_ind(sample_a, sample_b, equal_var=False, alternative="greater").pvalue)


def bonferroni(p: float, m: int = 3) -> float:
    return min(1.0, p * m)
