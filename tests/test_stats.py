import numpy as np

from src import stats
from src.metrics import evaluate


def test_mcnemar_identical_predictions_is_one():
    y = np.array([0, 1, 1, 0]); p = np.array([0, 1, 0, 0])
    assert stats.mcnemar_exact(y, p, p) == 1.0


def test_mcnemar_known_value():
    # 10 discordant pairs, all favour model A -> p = 2 * 0.5**10
    y = np.ones(10, dtype=int); a = np.ones(10, dtype=int); b = np.zeros(10, dtype=int)
    assert abs(stats.mcnemar_exact(y, a, b) - 2 * 0.5 ** 10) < 1e-12


def test_corrected_ttest_is_more_conservative_than_paired():
    a = [0.95, 0.96, 0.94, 0.95, 0.97]; b = [0.94, 0.94, 0.93, 0.94, 0.95]
    assert stats.corrected_resampled_ttest(a, b, 800, 100) > stats.paired_ttest(a, b)


def test_wilcoxon_minimum_with_five_pairs():
    assert abs(stats.wilcoxon([2, 3, 4, 5, 6], [1, 1, 1, 1, 1]) - 0.0625) < 1e-9


def test_bonferroni_caps_at_one():
    assert stats.bonferroni(0.5, 3) == 1.0 and stats.bonferroni(0.01, 3) == 0.03


def test_f1_spam():
    m = evaluate([1, 1, 0, 0], [1, 0, 0, 0])
    assert m["precision"] == 1.0 and m["recall"] == 0.5 and abs(m["f1_spam"] - 2 / 3) < 1e-9
