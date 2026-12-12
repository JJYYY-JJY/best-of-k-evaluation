"""Raw-index simulation of capped split and signed decisions. NumPy only.

Each output row is (estimate, pairs purchased, eligible slates).
No simulation on import. All randomness comes from the supplied Generator.
"""
from math import comb
from operator import index

import numpy as np


def _negative_law(L):
    """Probabilities -3*c_j for ascending ranks j=1,...,3L-1."""
    K, D = 2*L, 3*L
    a, b = comb(D, K), comb(D, L)
    # Integer subtraction retains exact zero masses, including rank D-1.
    weights = [3*(a*comb(i, L-1) - b*comb(i, K-1)) for i in range(D-1)]
    if min(weights) < 0 or sum(weights) != a*b:
        raise ArithmeticError("Invalid negative rank distribution")
    return np.array([w/(a*b) for w in weights], dtype=np.float64)


def _draw(s, L, rng, size, neg):
    """Draw slates, returning question, higher and lower raw indices, eligibility."""
    depth = (2 if neg is None else 3)*L
    q = rng.integers(len(s), size=size)
    idx = rng.integers(100, size=(size, depth))
    score = s[q[:, None], idx]
    # Repeated occurrences of the same original index get fresh priorities.
    priority = rng.random(score.shape)
    rows = np.arange(size)
    if neg is None:
        def best(start):
            block = score[:, start:start+L]
            p = priority[:, start:start+L]
            tied = block == block.max(axis=1, keepdims=True)
            return start + np.where(tied, p, -1.0).argmax(axis=1)

        left, right = best(0), best(L)
        left_wins = score[rows, left] > score[rows, right]
        high = np.where(left_wins, left, right)
        low = np.where(left_wins, right, left)
    else:
        order = np.lexsort((priority, score), axis=1)
        rank = rng.choice(len(neg), size=size, p=neg)
        high = order[:, -1]
        low = order[rows, rank]
    active = score[rows, high] > score[rows, low]
    return q, idx[rows, high], idx[rows, low], active


def _episodes(y, s, L, rng, count, total, h, neg):
    """Stream complete episodes, retaining only the pair indices until purchase."""
    scale = 2 if neg is None else 3
    depth = scale*L
    out = np.zeros((count, 3), dtype=np.float64)
    # Bound the candidate matrices even for a single very long episode.
    max_slates = max(1, 262144//depth)
    batch = max(1, min(256, max_slates//total))
    for start in range(0, count, batch):
        b = min(batch, count-start)
        shape = (b, total)
        q, high, low = (np.empty(shape, dtype=np.intp) for _ in range(3))
        active = np.empty(shape, dtype=bool)
        buffers = [arr.ravel() for arr in (q, high, low, active)]
        for first in range(0, b*total, max_slates):
            end = min(first+max_slates, b*total)
            draws = _draw(s, L, rng, end-first, neg)
            for buf, values in zip(buffers, draws):
                buf[first:end] = values

        for e in range(b):
            eligible = np.flatnonzero(active[e])
            N = eligible.size
            if not N:
                continue  # All three entries remain zero.
            chosen = (eligible if N <= h else
                      rng.choice(eligible, size=h, replace=False))
            # Query only the purchased pairs. Selection is over slates, so
            # repeated questions and candidate indices are never deduplicated.
            questions = q[e, chosen]
            winner = y[questions, high[e, chosen]]
            loser = y[questions, low[e, chosen]]
            # Cast before subtracting to handle boolean and unsigned labels.
            diff = winner.astype(np.float64) - loser.astype(np.float64)
            estimate = (N/total) * (diff.mean()/scale)
            out[start+e] = estimate, chosen.size, N
    return out


def simulate(y, s, L, rng, count=4096, t=300, h=150):
    """Return dict(split=array, signed=array), each shaped (count, 3).

    Inputs y and s are aligned (Q, 100) binary labels and finite real scores.
    Pass a numpy.random.Generator. For each episode, split draws t slates of
    depth 2L and signed draws 2t/3 slates of depth 3L. Both spend 2Lt draws.
    Every slate samples a fresh uniform question and iid candidate indices
    with replacement. The two protocols use successive draws of the same RNG.

    Columns are the signed estimate of A_(2L)-A_L, number of label pairs
    purchased, and number N eligible before capping. Equal scores are skipped.
    For N>0 a uniform subset of min(h,N) eligible slates is labeled without
    replacement. Its mean contrast is multiplied by N / total slates. If
    N=0 the entire row is zero. The cap h is in pairs, not individual labels.
    """
    L, count, t, h = map(index, (L, count, t, h))
    if min(L, t, h) < 1 or count < 0 or t % 3:
        raise ValueError("Require positive L, t, h, t divisible by 3, and count >= 0")
    y, s = np.asarray(y), np.asarray(s)
    if s.ndim != 2 or s.shape[1] != 100 or not len(s) or y.shape != s.shape:
        raise ValueError("Expected aligned nonempty (Q, 100) label and score matrices")
    if s.dtype.kind not in "biuf" or not np.isfinite(s).all():
        raise ValueError("Expected finite real scores")
    neg = _negative_law(L)
    return {
        "split": _episodes(y, s, L, rng, count, t, h, None),
        "signed": _episodes(y, s, L, rng, count, 2*t//3, h, neg),
    }
