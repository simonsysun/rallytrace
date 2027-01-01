"""Localization F1. Count a wrong position as both a missed target and a false alarm."""
import numpy as np


def counts(truth, prediction, radius=4):
    gt, out = map(np.asarray, (truth, prediction))
    if gt.ndim != 2 or gt.shape[1] != 2 or gt.shape != out.shape:
        raise ValueError("expected matching N by 2 arrays")
    if not np.isfinite(gt).all() or not np.isfinite(out).all():
        raise ValueError("non-finite position")
    visible = np.any(gt != 0, axis=1)
    issued = np.any(out != 0, axis=1)
    hit = np.linalg.norm(gt.astype(float) - out, axis=1) <= radius
    return np.array([(visible & issued & hit).sum(), (visible & issued & ~hit).sum(),
                     (~visible & issued).sum(), (visible & ~issued).sum(), (~visible & ~issued).sum()])


def metrics(c):
    tp, wrong, false, miss, _ = np.moveaxis(np.asarray(c, dtype=float), -1, 0)
    pos, calls = tp + wrong + miss, tp + wrong + false
    return np.stack([tp / np.maximum(1, calls), tp / np.maximum(1, pos),
                     2 * tp / np.maximum(1, calls + pos)], axis=-1)


def check():
    gt = [[1, 1], [1, 1], [0, 0], [2, 2], [0, 0]]
    pred = [[5, 1], [6, 1], [3, 4], [0, 0], [0, 0]]
    c = counts(gt, pred)
    assert list(c) == [1, 1, 1, 1, 1]
    assert np.allclose(metrics(c), 1 / 3)
    assert np.all(metrics(counts(gt, gt)) == 1)
    assert np.all(metrics(counts(gt, np.zeros_like(gt))) == 0)
    assert metrics(counts([[1, 1]], [[8, 1]]))[1] == 0


if __name__ == "__main__":
    check()
