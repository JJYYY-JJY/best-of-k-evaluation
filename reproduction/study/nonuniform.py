"""Finite categorical laws with replacement, uniform weighting of questions.

Each row contains candidates with fixed scores, binary labels and probabilities.
Exact zero probabilities are padding. All positive masses participate, even when
tiny. Probability rows within 1e-10 (absolute) of one are renormalized, otherwise
rejected. Float64 rounding applies, including possible underflow of powers.
Tied score groups use probability-weighted label fractions. No data I/O.

With X = c * (Y_top - Y_lower) given unequal scores, b the conditional
probability of unequal scores, the hard.Panel convention is
  pi=P(b>0), r=E[b], delta=E[b X], v=E[b X^2], u=E[b^2 X^2].
The extra b2=E[b^2] is label-free. Set X=0 when b=0.
"""
from functools import lru_cache
from math import comb
from operator import index

import numpy as np


def _groups(y, s, p):
    """Pack nonzero categories by increasing score; unused groups are zeros."""
    y, s, p = (np.asarray(a, dtype=np.float64) for a in (y, s, p))
    if y.ndim != 2 or not y.size or s.shape != y.shape or p.shape != y.shape:
        raise ValueError("y, s, p must share a nonempty question-by-candidate shape")
    if not np.all(np.isfinite(s)) or not np.all((y == 0) | (y == 1)):
        raise ValueError("finite scores and binary labels required")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("invalid categorical probabilities")
    total = p.sum(axis=1, keepdims=True)
    if np.any(np.abs(total - 1.) > 1e-10):
        raise ValueError("row probabilities must sum to one within 1e-10")
    perm = np.argsort(s, axis=1, kind="stable")
    q, k = np.nonzero(np.take_along_axis(p, perm, axis=1))
    col = perm[q, k]
    scores = s[q, col]
    start = np.r_[True, (q[1:] != q[:-1]) | (scores[1:] != scores[:-1])]
    seq = start.cumsum()
    group = seq - np.repeat(seq[np.r_[True, q[1:] != q[:-1]]], np.bincount(q))
    # Store both labels' masses, avoiding loss of rare errors in 1-P(correct).
    joint = np.zeros((*p.shape, 2))
    np.add.at(joint, (q, group, y[q, col].astype(int)), p[q, col] / total[q, 0])
    mass = joint.sum(axis=-1)
    labels = np.divide(joint, mass[..., None], out=np.zeros_like(joint),
                       where=mass[..., None] > 0)
    return mass, labels


def _gap(x, k):
    """1-(1-x)^k without cancellation at x near zero."""
    with np.errstate(divide="ignore"):
        return -np.expm1(k * np.log1p(-np.minimum(x, 1.)))


def curve(y, s, p, k):
    """Per-question probability of a correct winner among k independent draws."""
    k = index(k)
    if k < 1:
        raise ValueError("k must be positive")
    mass, labels = _groups(y, s, p)
    F = mass.cumsum(axis=1)
    share = np.divide(mass, F, out=np.zeros_like(mass), where=F > 0)
    wins = F**k * _gap(share, k)
    return (wins * labels[..., 1]).sum(axis=1)


@lru_cache(maxsize=32)
def _coeff(L, K, d):
    # For z top ties, A and E are the probabilities that a uniform L- or
    # K-subset avoids the top group. Subprobability density of the lower
    # endpoint among the strict-lower conditional percentiles x is
    #   (A L x^(L-1) - E K x^(K-1))/c
    # = w0 L x^(L-1) + w1 KL/(K-L) x^(L-1)(1-x^(K-L)).
    # Both components integrate to one; w0,w1 are nonnegative for d<=K+L.
    # Compute the numerator of w0 with integers to retain exact zeros.
    dL, dK = comb(d, L), comb(d, K)
    rows = []
    for z in range(1, d-L+1):
        nL, nK = comb(d-z, L), comb(d-z, K)
        w0 = d*(L*nL*dK - K*nK*dL) / ((K-L)*L*dL*dK)
        w1 = d*nK / (L*dK)
        b = w0+w1
        rows.append((1., b, b*b, w0, w1, b*w0, b*w1))
    z = np.arange(1, d-L+1)
    counts = np.array([comb(d, int(j)) for j in z], dtype=float)
    # Polynomials of degree at most K-1 integrate exactly with ceil(K/2) nodes.
    x, w = np.polynomial.legendre.leggauss((K+1)//2)
    return z, counts, np.array(rows), (x+1)/2, w/2


def _lower_laws(mass, labels, L, K, nodes, weights):
    """Return lower label laws for both density components at each possible maximum."""
    H = mass.shape[1]
    # Lower conditional CDF intervals. Sum the upper tail separately so a
    # narrow interval near 1 remains observable even when its left CDF rounds to 1.
    below = mass[:, None, :] * np.tri(H, k=-1)
    total = below.sum(axis=-1, keepdims=True)
    span = np.divide(below, total, out=np.zeros_like(below), where=total > 0)
    left = np.zeros_like(span)
    right_tail = np.zeros_like(span)
    left[..., 1:] = span[..., :-1].cumsum(axis=-1)
    right_tail[..., :-1] = span[..., :0:-1].cumsum(axis=-1)[..., ::-1]
    base, tilted = np.zeros_like(span), np.zeros_like(span)
    for t, weight in zip(nodes, weights):
        x = left + t*span
        complement = right_tail + (1-t)*span
        val = weight * L * span * x**(L-1)
        base += val
        tilted += val * _gap(complement, K-L) * (K/(K-L))
    return base @ labels, tilted @ labels


def moments(y, s, p, L=8, K=16, d=16):
    """Return hard.Panel-compatible scalar moments plus b2 for K<=d<=K+L."""
    L, K, d = map(index, (L, K, d))
    if not 1 <= L < K <= d <= K+L:
        raise ValueError("require 1<=L<K<=d<=K+L")
    mass, labels = _groups(y, s, p)
    c = (K-L)/d
    z, counts, coeff, nodes, weights = _coeff(L, K, d)
    strict = np.zeros_like(mass)
    strict[:, 1:] = mass[:, :-1].cumsum(axis=1)
    # Probability of this maximum score and z occurrences of it.
    P = counts * mass[..., None]**z * strict[..., None]**(d-z)
    pi, r, b2, m0, m1, t0, t1 = np.moveaxis(P @ coeff, -1, 0)
    lower0, lower1 = _lower_laws(mass, labels, L, K, nodes, weights)
    # Opposite labels contribute to discordance. Positive differences have
    # top label 1, negative differences have top label 0.
    opposite = labels[..., ::-1]
    den = mass.shape[0]
    signed = ((m0[..., None]*lower0 + m1[..., None]*lower1)*opposite).sum(axis=(0, 1))/den
    squared = ((t0[..., None]*lower0 + t1[..., None]*lower1)*opposite).sum()/den
    # Only guard the probability boundaries against roundoff. Never remove
    # a positive atom or set a small discordance probability to zero.
    prob = lambda x: min(1., float(x.sum()/den))
    return dict(d=d, c=c, pi=prob(pi), r=prob(r),
                delta=float(c*(signed[0]-signed[1])), v=float(c*c*signed.sum()),
                u=float(c*c*squared), b2=prob(b2))


def test_enumeration():
    """Independent finite rational oracle; no study code or panel input."""
    from fractions import Fraction as F
    from itertools import combinations, product
    from math import prod

    y = [[1, 0, 1, 0, 1], [0, 1, 1, 0, 0]]
    s = [[3, 3, 1, 2, 8], [-2, 4, 0, 0, 1]]
    p = [[F(1,7), F(3,7), F(2,7), F(1,7), F(0)],
         [F(1,11), F(2,11), F(5,11), F(3,11), F(0)]]

    def slates(q, depth):
        # Enumerate ordered iid draws. Their positions, conditional on a
        # multiset, are uniformly permuted, so stable ties give fair priority.
        for draw in product(range(4), repeat=depth):
            pr = prod(p[q][i] for i in draw)
            yield sorted(draw, key=s[q].__getitem__), pr

    for k in (1, 2, 3, 4):
        exact = [sum(pr*y[q][a[-1]] for a, pr in slates(q, k)) for q in range(2)]
        np.testing.assert_allclose(curve(y, s, p, k), list(map(float, exact)),
                                   rtol=3e-13, atol=1e-15)
    for L, K, d in ((1, 2, 2), (1, 2, 3), (2, 3, 3), (2, 3, 4), (2, 3, 5)):
        def max_rank_law(k):
            sets = list(combinations(range(d), k))
            return [F(sum(a[-1] == j for a in sets), len(sets)) for j in range(d)]
        diff = [x-z for x, z in zip(max_rank_law(K), max_rank_law(L))]
        c = diff[-1]
        neg = [-x/c for x in diff[:-1]]
        expected = dict.fromkeys(("pi", "r", "b2", "delta", "v", "u"), F(0))
        for q in range(2):
            for a, pr in slates(q, d):
                top = a[-1]
                pairs = [(neg[j], c*(y[q][top]-y[q][i])) for j, i in enumerate(a[:-1])
                         if s[q][i] != s[q][top]]
                b = sum(t for t, x in pairs)
                val = sum(t*x for t, x in pairs)
                sq = sum(t*x*x for t, x in pairs)
                for key, value in zip(expected, (int(b>0), b, b*b, val, sq, b*sq)):
                    expected[key] += pr*value/2
        expected.update(d=d, c=c)
        actual = moments(y, s, p, L, K, d)
        assert actual.keys() == expected.keys()
        for key in expected:
            np.testing.assert_allclose(actual[key], float(expected[key]),
                                       rtol=3e-13, atol=1e-15, err_msg=f"{d=}, {key=}")
    # A rare error inside a tied group survives even if 1-eps rounds to 1.
    eps = 1e-22
    rare = moments([[1,0,1]], [[0,1,1]], [[0.5,eps,0.5]], 1, 2, 3)
    np.testing.assert_allclose(rare["v"], eps/6, atol=0, rtol=1e-13)
    np.testing.assert_allclose(curve([[1,0]], [[1,0]], [[eps,1.]], 16),
                               [16*eps], atol=0, rtol=1e-13)
    for d in (16, 20, 24):
        result = moments(y, s, p, d=d)
        exact = (curve(y, s, p, 16)-curve(y, s, p, 8)).mean()
        np.testing.assert_allclose(result["delta"], exact, rtol=1e-12, atol=2e-15)
        tied = moments(y, np.ones_like(s), p, d=d)
        assert all(tied[key] == 0 for key in ("pi","r","delta","v","u","b2"))


if __name__ == "__main__":
    test_enumeration()
    print("Categorical enumeration and analytic checks passed.")
