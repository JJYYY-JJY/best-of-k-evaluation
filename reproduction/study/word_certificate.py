"""Construct and independently verify interval certificates for word reversals.

The alternative uses dyadic mixture weights (and in exact mode, a linear
correction proved to exist). No solver tolerances enter the reported bounds.
"""
import ctypes
from fractions import Fraction as Q
from math import isqrt, lcm, floor, log2
from pathlib import Path
import numpy as np
from scipy.linalg import qr
from word_search import TOTAL, DEPTH, SIZE, NT, KEEP, BITS, wordlaw, rank_arrays

DEN = 1 << 50
RHO = 1 << 96
LCM = lcm(*range(1, SIZE+1))


def upper_tv(P, Qnum, den, n):
    """Upper bound TV at n samples, quantized upwards in units of 2^-96."""
    assert sum(P) == sum(Qnum) == den and min(P) >= 0 and min(Qnum) >= 0
    affinity = sum(isqrt(p*q*RHO**2) for p, q in zip(P, Qnum))//den
    x = RHO**(2*n)-affinity**(2*n)
    return min(Q(1), Q((isqrt(x)+RHO**(n-1))//RHO**(n-1), RHO))


def check_contraction(R, At, scale, strict=False):
    if strict:
        e = (R.astype(object)@At.T.astype(object))-(1 << scale)*np.eye(len(R), dtype=object)
        return 2*max(abs(e).sum(axis=1)) < (1 << scale)
    f = ctypes.CDLL(str(Path('out/word_law.so').resolve())).contraction
    f.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    f.restype = ctypes.c_int
    assert At.flags.c_contiguous and R.flags.c_contiguous and R.dtype == At.dtype == np.int64
    assert R.shape == At.shape == (len(KEEP), len(KEEP))
    return bool(f(len(KEEP), scale, R.ctypes.data, At.ctypes.data))


def radius(At, residual, strict=False):
    """For A d = -residual, prove max|d| <= 2 max|R residual|/scale."""
    assert At.shape == (len(KEEP), len(KEEP))
    B = np.linalg.inv(At.T.astype(float))
    scale = min(116, floor(54-log2(abs(B).max())))
    if scale < 2:
        raise ArithmeticError('unstable inverse')
    R = np.ascontiguousarray(np.rint(np.ldexp(B, scale)), dtype=np.int64)
    if not check_contraction(R, At, scale, strict=strict):
        raise ArithmeticError('no certified contraction')
    bound = int(np.max(abs(R.astype(object)@np.asarray(residual, dtype=object))))
    return Q(2*bound, 1 << scale)


def lattice(x):
    return np.floor(np.clip(x, 0, 1)*(1-2**-20)*DEN).astype(np.int64)


def denominator(k):
    return SIZE**k*LCM


def numerators(y, ends, k):
    """Unnormalized exact per-prompt A_k numerators for a given assignment."""
    at = np.flatnonzero(ends)
    left = np.diff(np.r_[-1, at])
    right = at % SIZE+1
    count = np.add.reduceat(y.ravel(), np.r_[0, at[:-1]+1])
    out = [0]*len(y)
    for j, a, b, z in zip(at, left, right, count):
        if not z:
            continue
        a, b, z = int(a), int(b), int(z)
        out[int(j)//SIZE] += z*(b**k-(b-a)**k)*(LCM//a)
    return out


def swaps(y, z):
    """A permutation in ascending score order. No original scores are stored."""
    plus = np.flatnonzero(z > y).tolist()
    minus = np.flatnonzero(z < y).tolist()
    assert len(plus) == len(minus)
    return [x for a, b in zip(plus, minus) for x in (a, b)]


def propose(trial, x, exact):
    u = lattice(x)
    active = np.flatnonzero(u > 0)
    basis = []
    if exact:
        if trial.rank != len(KEEP) or len(active) < len(KEEP):
            raise ArithmeticError('insufficient support')
        # QR on the whitened matrix proposes columns only.
        _, _, ix = qr(trial.eq[:, active], pivoting=True, mode='economic')
        basis = ix[:len(KEEP)].tolist()
    plan = [[int(trial.row[t]), int(u[t]), swaps(trial.y[trial.row[t]], trial.z[t])] for t in active]
    return dict(denominator=DEN, basis=basis, components=plan)


def unpack(y, ends, plan):
    assert plan['denominator'] == DEN
    amounts = []
    alts = []
    index = []
    for r, u, perm in plan['components']:
        assert 0 <= r < len(y) and 0 < u <= DEN and type(u) is int
        assert len(perm) % 2 == 0 and all(0 <= j < SIZE for j in perm)
        alt = y[r].copy()
        for i, j in zip(perm[::2], perm[1::2]):
            alt[i], alt[j] = alt[j], alt[i]
        assert alt.sum() == y[r].sum()
        amounts.append(u)
        alts.append(alt)
        index.append(r)
    if not alts:
        raise ArithmeticError('empty support')
    return np.asarray(alts), np.asarray(index), amounts


def verify(labels, scores, plan, k=64, nlogs=500, strict=False, keep_extra=False):
    """Return exact fractions. All scalar inequalities are decided before conversion to float."""
    y, ends = rank_arrays(labels, scores)
    n = len(y)
    z, row, u = unpack(y, ends, plan)
    words = wordlaw(y, ends)
    diffs = wordlaw(z, ends[row])-words[row]
    residual = diffs.T.astype(object)@np.asarray(u, dtype=object)
    for t in range(DEPTH+1):
        assert sum(residual[BITS == t]) == 0
    basis = plan['basis']
    correction = Q(0)
    if basis:
        assert len(set(basis)) == len(basis) == len(KEEP) and all(0 <= i < len(row) for i in basis)
        At = np.ascontiguousarray(diffs[basis][:, KEEP], dtype=np.int64)
        correction = radius(At, residual[KEEP], strict=strict)
        if min(u[i] for i in basis) <= correction:
            raise ArithmeticError('cannot certify positive weights')
    totals = [0]*n
    for i, amount in zip(row, u):
        totals[i] += amount
    for i in basis:
        totals[row[i]] += correction
    if max(totals) > DEN:
        raise ArithmeticError('cannot certify row sum')
    if basis:
        tv = Q(0)
    else:
        P = [int(q)*DEN for q in words.astype(object).sum(axis=0)]
        alt = [p+int(q) for p, q in zip(P, residual)]
        tv = upper_tv(P, alt, DEN*n*TOTAL, nlogs)
    answer = {'tv_upper': tv, 'minimax_lower': (1-tv)/2, 'weight_radius': correction/DEN}
    # The denominator at depth eight is the same H^8 for every word.
    level = Q(int(words[:, 1::2].astype(object).sum()), n*TOTAL)
    for kk in ([12, 16, 32, 64] if keep_extra else [k]):
        orig = numerators(y, ends, kk)
        new = numerators(z, ends[row], kk)
        normalizer = denominator(kk)
        initial = Q(sum(orig), n*normalizer)-level
        # For nonexact matches, the alternate depth-eight accuracy can change.
        shift8 = Q(0) if basis else Q(int(sum(residual[1::2])), n*DEN*TOTAL)
        center = (initial-shift8
                  + Q(sum(w*(val-orig[i]) for w, val, i in zip(u, new, row)), n*DEN*normalizer))
        error = len(basis)*correction/(n*DEN)
        lo, hi = center-error, center+error
        if initial > 0:
            opposite = -hi
        elif initial < 0:
            opposite = lo
        else:
            raise ArithmeticError('zero baseline change')
        key = '' if kk == k else str(kk)+'_'
        answer.update({key+'initial': initial, key+'lower': lo, key+'upper': hi,
                       key+'opposite': opposite, key+'shift8': shift8})
    return answer
