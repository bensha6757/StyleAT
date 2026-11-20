"""Verification thresholds at a target FPR and robust accuracy (TPR under attack)."""
import numpy as np
import yaml


def threshold_at_fpr(scores, labels, folds, fpr_targets=(0.01, 0.001)):
    """Calibrate cosine-similarity thresholds on a labelled pairs set (e.g. LFW's 6,000 pairs).

    For every candidate threshold (every unique score, descending) the FPR/TPR are computed
    per fold and averaged over folds; for each target FPR the threshold whose averaged FPR is
    closest to the target is returned.  This is the procedure used for the paper.

    Returns a list of dicts: ``{'fpr_threshold', 'threshold', 'fpr', 'tpr'}``.
    """
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels).astype(bool)
    folds = np.asarray(folds)
    thresholds = np.unique(scores)[::-1]
    fprs, tprs = [], []
    for f in np.unique(folds):
        s, y = scores[folds == f], labels[folds == f]
        pos, neg = np.sort(s[y]), np.sort(s[~y])
        # number of scores >= th  ==  n - searchsorted(left)
        tp = len(pos) - np.searchsorted(pos, thresholds, side='left')
        fp = len(neg) - np.searchsorted(neg, thresholds, side='left')
        tprs.append(tp / len(pos))
        fprs.append(fp / len(neg))
    avg_fpr, avg_tpr = np.mean(fprs, axis=0), np.mean(tprs, axis=0)
    out = []
    for target in fpr_targets:
        i = int(np.argmin(np.abs(avg_fpr - target)))
        out.append({'fpr_threshold': float(target), 'threshold': float(thresholds[i]),
                    'fpr': float(avg_fpr[i]), 'tpr': float(avg_tpr[i])})
    return out


def load_thresholds(path):
    """``{model_name: {fpr: threshold}}`` from a YAML file (see ``data/thresholds.yaml``)."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return {name: {float(k): float(v) for k, v in d.items()} for name, d in raw.items()}


def accuracy(similarities, threshold):
    """Fraction of positive pairs still verified (similarity >= threshold)."""
    sims = np.asarray(similarities)
    return float((sims >= threshold).mean()) if len(sims) else float('nan')
