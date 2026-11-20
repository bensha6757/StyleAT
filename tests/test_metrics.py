import numpy as np
import pytest

from boundstyle.metrics import threshold_at_fpr, accuracy, load_thresholds


def reference_threshold_at_fpr(scores, labels, folds, fpr_targets):
    """Literal re-implementation of the original per-threshold confusion-matrix loop."""
    scores, labels, folds = np.asarray(scores, np.float32), np.asarray(labels), np.asarray(folds)
    thresholds = sorted(np.unique(scores), reverse=True)
    fprs, tprs = [], []
    for f in np.unique(folds):
        s, y = scores[folds == f], labels[folds == f]
        tpr, fpr = [], []
        for th in thresholds:
            pred = (s >= th).astype(int)
            tp = int(((pred == 1) & (y == 1)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            tn = int(((pred == 0) & (y == 0)).sum())
            tpr.append(tp / (tp + fn))
            fpr.append(fp / (fp + tn))
        fprs.append(fpr)
        tprs.append(tpr)
    avg_fpr, avg_tpr = np.mean(fprs, axis=0), np.mean(tprs, axis=0)
    out = []
    for t in fpr_targets:
        i = int(np.argmin(np.abs(avg_fpr - t)))
        out.append((float(thresholds[i]), float(avg_fpr[i]), float(avg_tpr[i])))
    return out


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_threshold_matches_reference_loop(seed):
    rng = np.random.RandomState(seed)
    n = 600
    labels = np.tile([1] * 300 + [0] * 300, 10)
    scores = np.where(labels == 1, rng.normal(0.6, 0.15, n * 10), rng.normal(0.05, 0.1, n * 10))
    scores = np.round(scores, 3)  # create ties
    folds = np.repeat(np.arange(10), n)
    targets = (0.01, 0.001, 0.1)
    ours = threshold_at_fpr(scores, labels, folds, fpr_targets=targets)
    ref = reference_threshold_at_fpr(scores, labels, folds, targets)
    for o, (th, fpr, tpr) in zip(ours, ref):
        assert o['threshold'] == th
        assert o['fpr'] == pytest.approx(fpr) and o['tpr'] == pytest.approx(tpr)


def test_accuracy():
    assert accuracy([0.1, 0.2, 0.3], 0.2) == pytest.approx(2 / 3)
    assert np.isnan(accuracy([], 0.2))


def test_shipped_thresholds_cover_all_models(repo_root):
    from boundstyle.fr_models import BACKBONE_TYPES
    th = load_thresholds(f'{repo_root}/data/thresholds.yaml')
    for name in list(BACKBONE_TYPES) + ['StyleAT-ResNet', 'StyleAT-RepVGG']:
        assert set(th[name]) == {0.01, 0.001}
        assert 0 < th[name][0.01] < th[name][0.001] < 1
    assert th['ResNet'][0.01] == pytest.approx(0.1628189)
    assert th['StyleAT-RepVGG'][0.01] == pytest.approx(0.2088608741760254)
