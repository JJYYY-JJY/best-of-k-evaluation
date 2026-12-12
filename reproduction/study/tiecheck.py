"""Independent raw-index check of three score-tie-skipping estimators.

Only NumPy and the standard library are needed. No simulation on import.
Ranks are ascending, so the largest score has rank d. The three estimators
share each trial's question, sampled positions and tie ordering. Trials are
independent. Repeated candidate indices remain distinct draw occurrences.
"""
from math import comb
from operator import index

import numpy as np


def _rank_laws(L):
    """Return positive mass C and the two disjoint rank sampling laws."""
    K, d = 2*L, 4*L
    a, b = comb(d, K), comb(d, L)
    # For j = i+1 the signed coefficient is num[i] / (a*b).
    # Compute signs before floating conversion, including exact zero ranks.
    num = [b*comb(i, K-1) - a*comb(i, L-1) for i in range(d)]
    mass = sum(v for v in num if v > 0)
    if not mass or sum(num) != 0:
        raise ArithmeticError("Invalid signed rank mass")
    pos = np.array([max(v, 0)/mass for v in num])
    neg = np.array([max(-v, 0)/mass for v in num])
    return mass/(a*b), pos, neg


def simulate(y, s, L, rng, count=100000):
    """Return {rule: (mean, P(nonzero), P(label pair))} over count iid trials.

    y and s have shape (questions, 100) with binary labels and finite real
    scores. Supply a numpy.random.Generator. K=2L, d=2K. Each trial draws
    one uniform question and d iid uniform positions with replacement.
    Score ties within a half or a rank block use per-occurrence priorities.
    If the two selected scores are equal, every rule skips and returns zero.

    nested: label the two half winners only when the second strictly wins.
            Return Y_second - Y_first, otherwise zero.
    split:  label both half winners whenever scores differ. Return
            (Y_higher - Y_lower)/2, otherwise zero.
    signed: sample positive and negative ranks independently on all d
            draws, label on unequal scores, return C*(Y_pos - Y_neg).

    Both probabilities use all trials as the denominator. A purchased pair
    with matching labels contributes to P(label pair) but not P(nonzero).
    """
    L, count = index(L), index(count)
    if L <= 0 or count <= 0:
        raise ValueError("L and count must be positive integers")
    y, s = np.asarray(y), np.asarray(s)
    if y.ndim != 2 or y.shape[1] != 100 or not len(y) or s.shape != y.shape:
        raise ValueError("Expected matching nonempty arrays of shape (Q, 100)")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("Expected binary labels")
    if s.dtype.kind not in "biuf" or not np.isfinite(s).all():
        raise ValueError("Expected finite real scores")

    K, d = 2*L, 4*L
    C, positive, negative = _rank_laws(L)
    scale = {"nested": 1.0, "split": 0.5, "signed": C}
    totals = {key: np.zeros(3, dtype=np.int64) for key in scale}
    # Cap both number of trials and number of sampled positions per batch.
    batch = max(1, min(4096, 262144//d))
    for start in range(0, count, batch):
        n = min(batch, count-start)
        row = np.arange(n)
        q = rng.integers(len(y), size=n)
        idx = rng.integers(100, size=(n, d))
        scores = s[q[:, None], idx]
        priority = rng.random((n, d))
        order = np.lexsort((priority, scores), axis=1)

        def record(key, hi, lo, take):
            # Access the two raw labels only for purchased pairs. Cast before
            # subtraction to avoid wraparound of uint8 and boolean labels.
            r = np.flatnonzero(take)
            a = y[q[r], idx[r, hi[r]]].astype(np.int8)
            b = y[q[r], idx[r, lo[r]]].astype(np.int8)
            diff = a-b
            totals[key] += (diff.sum(dtype=np.int64), np.count_nonzero(diff), r.size)

        # Restrict the same total ordering to each original half of [0,K).
        desc = order[:, ::-1]
        first = desc[row, (desc < L).argmax(axis=1)]
        second = desc[row, ((desc >= L) & (desc < K)).argmax(axis=1)]
        s1, s2 = scores[row, first], scores[row, second]
        better = s2 > s1
        record("nested", second, first, better)
        record("split", np.where(better, second, first),
               np.where(better, first, second), s1 != s2)

        # Independent ranks, dependent order statistics on the same slate.
        pos = order[row, rng.choice(d, size=n, p=positive)]
        neg = order[row, rng.choice(d, size=n, p=negative)]
        record("signed", pos, neg, scores[row, pos] != scores[row, neg])

    return {name: (scale[name]*int(total)/count, int(nonzero)/count, int(pairs)/count)
            for name, (total, nonzero, pairs) in totals.items()}
