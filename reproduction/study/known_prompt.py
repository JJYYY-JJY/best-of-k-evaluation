"""Deterministic scorer alternatives, one per observed question identity.

The prompts themselves may be disclosed. Each alternative keeps the generator,
labels and score multiset of that empirical prompt. The only hidden observables
are raw scores, tie flags, and candidate identities. All attacks are existence
witnesses on binary arrays, not learned or implementable scoring networks.
"""
import json
import math
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import numpy as np

import crossword
from word_search import rank_arrays, weights, TOTAL
from word_certificate import swaps

H = 100
LOW = 8
K = 64
RES = 1 << 96
MIN_ERR = Q(2, 5)
SIZES = (500, 2000, 8000)
TARGET = Q(1, 200)


@lru_cache(None)
def patterns(t):
    return np.array([[int(b) for b in f'{i:08b}'] for i in range(256)
                     if i.bit_count() == t], dtype=np.uint8)


def alternatives(y, ends, w, sign):
    """Keep every distinct assignment in the top eight. Add six local
    orders that extremize the target contribution on larger suffixes."""
    z = []
    rows = []
    for r, (yr, er) in enumerate(zip(y, ends)):
        if yr.min() == yr.max() or er.sum() <= 1:
            continue
        all8 = patterns(int(yr[-8:].sum()))
        cand = np.repeat(yr[None, :], len(all8)+6, axis=0)
        cand[:len(all8), -8:] = all8
        for j, t in enumerate((12, 16, 24, 32, 64, 100)):
            # Assign high labels to low contrast weights for positive changes.
            ix = np.argsort(sign*w[r, -t:], kind='stable')
            cand[j+len(all8), H-t+ix] = np.sort(yr[-t:])[::-1]
        active = (sign*((yr[None, :].astype(float)-cand)@w[r])) > 1.e-14
        cand = cand[active]
        if not len(cand):
            continue
        first = np.r_[0, 1+np.flatnonzero(er)[:-1]]
        _, unique = np.unique(np.add.reduceat(cand, first, axis=1), axis=0, return_index=True)
        z.append(cand[unique])
        rows.extend([r]*len(unique))
    if not z:
        return np.empty((0, H), np.uint8), np.zeros(0, dtype=int)
    return np.concatenate(z), np.asarray(rows, int)


def menu(y, ends):
    n = len(y)
    w = weights(ends, K)-weights(ends, LOW)
    baseline = np.sum(w*y)/n
    sign = np.sign(baseline)
    law = crossword.compute(y, ends)
    z, rows = alternatives(y, ends, w, sign)
    gain = np.sum(sign*(y[rows].astype(float)-z)*w[rows], axis=1)
    assert np.array_equal(z.sum(1), y[rows].sum(1))
    cost = np.zeros(len(rows))
    for off in range(0, len(rows), 2048):
        ix = slice(off, off+2048)
        r = rows[ix]
        pi = crossword.compute(z[ix], ends[r])
        assert pi.min() >= 0 and np.all(pi.sum(1) == TOTAL)
        cost[ix] = np.sum((np.sqrt(law[r])-np.sqrt(pi))**2, axis=1)/(2*TOTAL)
    # Per-row lower convex chains, then increasing marginal cost across rows.
    chain = []
    limits = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))]
    for r in range(n):
        opts = range(limits[r], limits[r+1])
        hull = [(0., 0., -1)]
        for g, c, k in sorted((gain[i], cost[i], i) for i in opts):
            if g <= 0 or g <= hull[-1][0]:
                continue
            while len(hull) > 1:
                (a, b, _), (d, e, _) = hull[-2:]
                if (e-b)*(g-d) < (c-e)*(d-a):
                    break
                hull.pop()
            hull.append((g, c, k))
        for j, ((a, b, _), (d, e, k)) in enumerate(zip(hull, hull[1:])):
            assert d > a and e >= b
            chain.append(((e-b)/(d-a), r, j, k, e-b, d-a))
    return baseline, z, rows, sorted(chain), gain, cost


def choose(y, z, rows, chain, costs, nlogs):
    # A floating-point search rule with slack. Every actual claimed bound
    # uses the exact dyadic lower bound on the affinity of the chosen laws.
    n = len(y)
    a = float(MIN_ERR)
    budget = (-n*math.expm1(math.log(4*a*(1-a))/(2*nlogs)))*(1-1.e-6)
    remain = budget
    selected = {}
    for _, r, _, k, change, gain in chain:
        if change > remain:
            break
        remain -= change
        selected[r] = k
    assert sum(costs[j] for j in selected.values()) <= budget+1e-11
    return [[r, swaps(y[r], z[k])] for r, k in sorted(selected.items())]


def reconstruct(y, plan):
    z = y.copy()
    changed = set()
    for r, moves in plan:
        assert 0 <= r < len(y) and r not in changed and len(moves) % 2 == 0
        changed.add(r)
        for i, j in zip(moves[::2], moves[1::2]):
            assert 0 <= i < H and 0 <= j < H
            z[r, i], z[r, j] = z[r, j], z[r, i]
    assert np.array_equal(z.sum(1), y.sum(1))
    return z


def value(y, ends, k):
    """Integer verification, exploiting (a-b) divides a^k-b^k."""
    prefix = np.flatnonzero(ends)
    lens = np.diff(np.r_[-1, prefix])
    pos = prefix % H+1
    hits = np.add.reduceat(y.ravel(), np.r_[0, prefix[:-1]+1])
    total = 0
    for a, c, w in zip(pos, hits, lens):
        if not c:
            continue
        a, c, w = int(a), int(c), int(w)
        q, r = divmod(a**k-(a-w)**k, w)
        assert not r
        total += c*q
    return Q(total, len(y)*H**k)


def risk_lower(rho, nlogs):
    """Downward-rounded Le Cam lower bound for the equal-prior risk."""
    u = int(rho*RES)
    v = RES**(2*nlogs)-u**(2*nlogs)
    if v == 0:
        return Q(1, 2)
    # Taking a ceiling after truncating to a 96-bit root enclosure keeps
    # the proof independent of float sqrt and underflow for large powers.
    # Instead of a giant root, shift the radicand down before taking isqrt.
    scale = 192*(nlogs-1)
    upper = math.isqrt(v >> scale)+1
    return max(Q(0), (1-Q(upper, RES))/2)


def certify(labels, scores, plan, nlogs, count_fn=crossword.compute):
    y, ends = rank_arrays(labels, scores)
    z = reconstruct(y, plan)
    original = count_fn(y, ends)
    alt = count_fn(z, ends)
    assert np.all(original.sum(1) == TOTAL) and np.all(alt.sum(1) == TOTAL)
    # Lower bound one affinity per prompt. For repeated iid draws with
    # observed prompt the joint affinity is the mean conditional affinity.
    # For one independent draw in EACH row the affinities multiply.
    acc = 0
    prod = RES
    for p, t in zip(original, alt):
        if np.array_equal(p, t):
            b = RES
        else:
            b = sum(math.isqrt(int(x)*int(v)*RES**2) for x, v in zip(p, t))//TOTAL
        assert 0 <= b <= RES
        acc += b
        prod = prod*b//RES
    rho = Q(acc, len(y)*RES)
    b8, a8 = (Q(int(v[:, 1::2].astype(object).sum()), len(y)*TOTAL) for v in [original, alt])
    assert b8 == value(y, ends, LOW) and a8 == value(z, ends, LOW)
    b = value(y, ends, K)-b8
    a = value(z, ends, K)-a8
    assert b != 0
    opposite = -a if b > 0 else a
    e = risk_lower(rho, nlogs)
    once = risk_lower(Q(prod, RES), 1)
    return dict(initial=b, alternate=a, opposite=opposite, shift8=a8-b8,
                rho_lower=rho, risk=e, risk_census=once)


def cell(y0, scores):
    y, ends = rank_arrays(y0, scores)
    original, z, rows, chain, gain, cost = menu(y, ends)
    results, plans = [], {}
    for nlogs in SIZES:
        plan = choose(y, z, rows, chain, cost, nlogs)
        d = certify(y0, scores, plan, nlogs)
        assert abs(original-float(d['initial'])) < 1e-12
        assert d['risk'] >= MIN_ERR
        feasible = int(d['opposite'] > 0)
        robust = int(min(abs(d['initial']), d['opposite']) >= TARGET)
        census = int(feasible and d['risk_census'] >= MIN_ERR)
        results.append(dict(nlogs=nlogs, q=len(y), candidates=len(rows), changed=len(plan),
                            reversal=feasible, robust=robust, census=census,
                            **{k: float(t) for k, t in d.items()}))
        plans[nlogs] = dict(plan=plan, bounds={k: str(t) for k, t in d.items()})
    return results, plans
