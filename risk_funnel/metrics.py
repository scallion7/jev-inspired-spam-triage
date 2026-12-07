import numpy as np


def metrics(actual, predicted):
    y, p = np.asarray(actual, dtype=int), np.asarray(predicted, dtype=int)
    if len(y) != len(p) or not len(y):
        raise ValueError("Expected matching non-empty labels and predictions")
    tn, fp, fn, tp = map(int, np.bincount(2 * y + p, minlength=4))
    return dict(n=len(y), positives=fn + tp, tn=tn, fp=fp, fn=fn, tp=tp,
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1), accuracy=(tp + tn) / len(y))


def best_threshold(actual, scores):
    candidates = np.linspace(.10, .90, 33)
    def rank(cut):
        m = metrics(actual, scores >= cut)
        return m["f1"], -abs(round(float(cut) - .5, 6)), m["precision"]
    return float(round(max(candidates, key=rank), 6))


def paired_delta(actual, left, right, families, seed, iterations=2000):
    """95% percentile interval, resampling template families jointly for both systems."""
    y = np.asarray(actual)
    keys, inverse = np.unique(families, return_inverse=True)
    counts = np.zeros((len(keys), 2, 4), dtype=int)
    for i, pred in enumerate((left, right)):
        np.add.at(counts[:, i, :], (inverse, 2 * y + np.asarray(pred, dtype=int)), 1)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(0, iterations, 50):
        batch = min(50, iterations - len(diffs))
        draw = rng.integers(len(keys), size=(batch, len(keys)))
        sums = counts[draw].sum(axis=1)
        f1 = 2 * sums[:, :, 3] / np.maximum(2 * sums[:, :, 3] + sums[:, :, 1] + sums[:, :, 2], 1)
        diffs.extend((f1[:, 0] - f1[:, 1]).tolist())
    return dict(delta=metrics(y, left)["f1"] - metrics(y, right)["f1"],
                low=float(np.quantile(diffs, .025)), high=float(np.quantile(diffs, .975)),
                bootstrap_draws=iterations)
