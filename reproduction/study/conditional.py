"""Analytic paired audits on iid questions, iid candidates with replacement.

Import with study/ on PYTHONPATH, or run from the project root. Run this
module with python -B for the self-contained finite enumeration test only.

For an unequal-score pair let X = ((K-L)/d) * (Y_top - Y_negative)
where the negative rank is sampled conditionally on unequal scores. Set X=0
when the conditional retention probability b is zero. The returned moments
are pi=P(b>0), r=E b, u=E b^2, delta=E[b X], v=E[b X^2], w=E[b^2 X^2].
In particular hard.Panel.moments calls the LAST quantity 'u'.
"""
from functools import lru_cache
from operator import index

import numpy as np
from scipy.special import roots_legendre
from scipy.stats import binom

import hard


@lru_cache(maxsize=16)
def _priority_grid(n):
    # Integrate any polynomial of degree <= n-1 on [0,1].
    x, w = roots_legendre((n + 1) // 2)
    return (1 + x) * 0.5, w * 0.5


def _suffix_probabilities(n, h, pi, r):
    """Probabilities that a tagged eligible row is in either untouched suffix.

    Give all n rows iid uniform priorities. At tagged priority t, the cap
    has already filled iff >=h other rows activated earlier (probability r*t
    per other row). All remaining rows already fit iff <=h-1 others have
    b>0 and are NOT earlier failures (probability pi-(pi-r)*t per row).
    These events are disjoint and independent of the tagged row's b and X
    given eligibility. Both integrands are polynomials in t. Use positive
    Gaussian quadrature, exact up to floating-point roundoff, avoiding the
    near-equal differences of truncated-binomial means when r is near pi.
    """
    if h >= n:
        return 1., 0.
    t, weights = _priority_grid(n)
    fits = binom.cdf(h - 1, n - 1, r + (pi - r) * t)
    filled = binom.sf(h - 1, n - 1, r * t)
    return float(weights @ fits), float(weights @ filled)


def _cap(n, h, p, second, delta):
    """Return n times variance and expected number of purchased labels."""
    if p == 0:
        return 0., 0.
    if h >= n:
        return second - delta**2, 2*n*p
    # E[min(Bin(n,p),h)] by size bias below the cap, and tail probability.
    labels = 2*(n*p*binom.cdf(h-1, n-1, p) + h*binom.sf(h, n, p))
    # B-1 = E[(1+Bin(n-1,p)-h)_+]/h. Direct sum is stable in thin tails.
    j = np.arange(h, n)
    excess = float((1+j-h) @ binom.pmf(j, n-1, p)) / h
    return second - delta**2 + excess*(second - delta**2/p), float(labels)


def row(y, s, L, K, d, G, h):
    """Return scalar analytics for fixed pair cap h and total score budget G.

    y and s are equally shaped nonempty question-by-candidate matrices of
    binary labels and finite scores. Every MSE is the variance of an unbiased
    estimator. Add delta**2 to recover the estimator's second raw moment.
    'raw' is ordinary Bernoulli retention, 'fallback' integrates retention
    only when all eligible rows fit, 'uniform' uniformly samples eligible rows
    with coefficients b, and 'prefix' is early integration in random order.
    Label counts are expectations in units of individual labels, not pairs.
    """
    L, K, d, G, h = map(index, (L, K, d, G, h))
    if not 1 <= L < K <= d <= K+L or G < d or G % d or h < 1:
        raise ValueError("require 1<=L<K<=d<=K+L, G a positive multiple of d, h>=1")
    y, s = np.asarray(y), np.asarray(s)
    if y.ndim != 2 or not y.size or y.shape != s.shape:
        raise ValueError("y and s must have the same nonempty 2-D shape")
    if not np.all((y == 0) | (y == 1)) or not np.isrealobj(s) or not np.isfinite(s).all():
        raise ValueError("require binary y and finite real s")

    panel = hard.Panel(y, s)
    m, _ = panel.moments(L, K, d)
    m["b2"] = hard.kernel(panel.H, L, K, d)[panel.i, panel.w, 2].sum() / panel.n
    return from_moments(m, G, h)


def from_moments(m, G, h):
    """Use hard.Panel convention u = E[b^2 X^2] and b2 = E[b^2]."""
    n = G // m["d"]
    assert m["d"]*n == G
    h = min(h, n)
    pi = m["pi"]
    r = min(pi, m["r"])
    u = m["b2"]
    u = float(np.clip(u, r*r/pi if pi else 0., r))
    v = float(np.clip(m["v"], 0., m["c"]**2*r))
    w = float(np.clip(m["u"], 0., v))
    delta = m["delta"] if r else 0.
    # Catch material discrepancies rather than hiding errors by clipping.
    if abs(delta)*m["c"] > v + 3e-11 or delta**2 > pi*w + 3e-11:
        raise ArithmeticError("inconsistent signed and unsigned moments")

    raw, raw_labels = _cap(n, h, r, v, delta)
    uniform, uniform_labels = _cap(n, h, pi, w, delta)
    all_fit = float(binom.cdf(h-1, n-1, pi))
    fallback = raw - all_fit*(v-w)
    fallback_labels = raw_labels + 2*n*all_fit*(pi-r)

    fits, filled = _suffix_probabilities(n, h, pi, r)
    # On the cap-filled branch the chosen X's are iid active observations.
    # Their sample mean squared is independent of the unexamined suffix.
    avg_sq = v/r/h + ((h-1)/h)*(delta/r)**2 if r else 0.
    prefix = raw - fits*(v-w) - filled*(r-u)*avg_sq
    if h == n:
        prefix = fallback = uniform
        fallback_labels = uniform_labels
    if min(prefix, fallback, uniform, raw) < -1e-10 or prefix > fallback + 1e-10:
        raise ArithmeticError("invalid variance or prefix dominance")
    if not raw_labels-1e-8 <= fallback_labels <= uniform_labels+1e-8:
        raise ArithmeticError("invalid label ordering")
    return dict(prefix_mse=max(0., float(prefix)/n),
                uniform_mse=max(0., float(uniform)/n),
                fallback_mse=max(0., float(fallback)/n),
                raw_mse=max(0., float(raw)/n),
                prefix_labels=uniform_labels, uniform_labels=uniform_labels,
                fallback_labels=float(fallback_labels), raw_labels=raw_labels,
                pi=pi, r=r, v=v, u=u, w=w, delta=delta)


def _enumerate(atoms, n, h):
    """Independent rational oracle for tiny laws of (mass, b, X)."""
    from fractions import Fraction as F
    from itertools import permutations, product
    from math import factorial, prod

    result = {}
    for draw in product(atoms, repeat=n):
        probs, b, x = zip(*draw)
        eligible = [i for i in range(n) if b[i]]
        m = len(eligible)
        mass = prod(probs) / factorial(m)
        for perm in permutations(eligible):
            for coins in product((0, 1), repeat=m):
                weight = mass * prod(b[i] if hit else 1-b[i]
                                     for i, hit in zip(perm, coins))
                if not weight:
                    continue
                active = [i for i, hit in zip(perm, coins) if hit]
                take = active[:h]
                raw = F(len(active), len(take))*sum(x[i] for i in take) if take else F(0)
                uniform = F(m, min(m,h))*sum(b[i]*x[i] for i in perm[:h]) if m else F(0)

                # Walk the actual prefix, leaving all suffix coins unused.
                selected = []
                for j in range(m+1):
                    if len(selected) == h:
                        prefix = sum(x[i] for i in selected)*(1+sum((b[i] for i in perm[j:]), F(0))/h)
                        bought = h
                        break
                    if len(selected) + m - j <= h:
                        prefix = sum(x[i] for i in selected) + sum(b[i]*x[i] for i in perm[j:])
                        bought = len(selected) + m - j
                        break
                    if coins[j]:
                        selected.append(perm[j])

                estimates = {"prefix": (prefix, bought), "raw": (raw, len(take)),
                             "uniform": (uniform, min(m,h))}
                estimates["fallback"] = estimates["uniform" if m <= h else "raw"]
                for name, (total, pairs) in estimates.items():
                    for key, value in (("mean", F(total, n)), ("second", F(total, n)**2),
                                       ("labels", 2*pairs)):
                        col = name + "_" + key
                        result[col] = result.get(col, F(0)) + weight*value
    delta = sum(p*b*x for p,b,x in atoms)
    for name in ("raw", "fallback", "uniform", "prefix"):
        assert result.pop(name+"_mean") == delta
        result[name+"_mse"] = result.pop(name+"_second") - delta**2
    result.update(pi=sum(p for p,b,x in atoms if b), r=sum(p*b for p,b,x in atoms),
                  u=sum(p*b*b for p,b,x in atoms), v=sum(p*b*x*x for p,b,x in atoms),
                  w=sum(p*b*b*x*x for p,b,x in atoms), delta=delta)
    return result


def test_enumeration():
    """Hand-specified toy inputs only. Enumerate every eligible priority and coin vector."""
    from fractions import Fraction as F
    # K=d=3,L=1. Three iid fair score bits give equal scores with probability
    # 1/4 and one or two high scores with probability 3/8 each. The lower
    # rank is equiprobable among ranks 1,2. Conditional unequal-score X is
    # +2/3, -2/3, or 0 according to the question's deterministic label rule.
    y = [[0,1], [0,1], [1,0], [1,1]]
    s = [[0,1]]*4
    # For L=2,K=3,d=4 the negative rank is 2 or 3 with probabilities
    # 2/3,1/3. At d=5 those two ranks each have probability 1/2.
    # Each tuple lists counts of binary score strings at b=0, b=1 and
    # b=partial, without calling the analytic score or rank kernels.
    cases = [(1, 3, (2,3,3), F(1,2), ((1,1), (3,1), (3,2), (3,4))),
             (2, 4, (6,4,6), F(2,3), ((3,1),)),
             (2, 5, (7,15,10), F(1,2), ((3,2),))]
    for L, d, (inactive, full, part), partial, budgets in cases:
        magnitude = F(3-L, d)
        atoms = [(F(inactive, 2**d), F(0), F(0))]
        for b, freq in ((F(1), full), (partial, part)):
            for count, x in ((2, magnitude), (1, -magnitude), (1, F(0))):
                atoms.append((F(freq*count, 4*2**d), b, x))
        for n, h in budgets:
            oracle = _enumerate(atoms, n, h)
            actual = row(y, s, L, 3, d, d*n, h)
            assert actual.keys() == oracle.keys()
            for key, expected in oracle.items():
                np.testing.assert_allclose(actual[key], float(expected), atol=5e-14, rtol=5e-14,
                                           err_msg=f"{L=}, {d=}, {n=}, {h=}, {key=}")
    # Boundary cases and large target budgets on artificial two-atom laws.
    for d in (16, 20, 24):
        zero = row(y, [[1,1]]*4, 8, 16, d, 4800, 150)
        assert not any(zero.values())
        z = row(y, s, 8, 16, d, 4800, 150)
        assert 0 <= z["prefix_mse"] <= z["fallback_mse"] <= z["raw_mse"]
        assert z["prefix_labels"] == z["uniform_labels"] <= 300+1e-10


if __name__ == "__main__":
    test_enumeration()
    print("Exact enumeration and artificial edge-case checks passed.")
