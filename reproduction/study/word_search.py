"""Search for alternative scoring assignments preserving the depth-eight word law.

Every new type uses the very same empirical answer distribution and the same
multiset of scores. Its scoring rule permutes this multiset over the answers.
The type, including the permutation, is fixed before drawing any answers.
"""
import ctypes
import time
from math import comb
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import svd
from scipy.optimize import linprog

SIZE = 100
DEPTH = 8
NT = 1 << DEPTH
TOTAL = SIZE**DEPTH
BITS = np.array([w.bit_count() for w in range(NT)])
# The sum over words with the same number of ones depends only on the
# total number of correct positions, unchanged even within question.
KEEP = np.array([w for w in range(NT) if w != (1 << BITS[w])-1])


def wordlaw(y, ends):
    assert y.ndim == 2 and y.shape == ends.shape and y.shape[1] == SIZE
    assert np.all(ends[:, -1]) and y.min() >= 0 and y.max() <= 1
    f = ctypes.CDLL(str(Path('out/word_law.so').resolve())).words8
    f.argtypes = [ctypes.c_int]+[ctypes.c_void_p]*3
    f.restype = None
    y = np.ascontiguousarray(y, dtype=np.uint8)
    ends = np.ascontiguousarray(ends, dtype=np.uint8)
    out = np.empty((len(y), NT), dtype=np.int64)
    f(len(y), y.ctypes.data, ends.ctypes.data, out.ctypes.data)
    b = y.astype(np.int64).sum(axis=1)
    assert out.min() >= 0 and np.all(out.sum(axis=1) == TOTAL)
    for k in range(DEPTH+1):
        assert np.all(out[:, BITS == k].sum(axis=1) ==
                      comb(DEPTH, k)*b**k*(SIZE-b)**(DEPTH-k))
    return out


def rank_arrays(y, s):
    order = np.argsort(s, axis=1, kind='stable')
    a = np.take_along_axis(s, order, axis=1)
    z = np.take_along_axis(y, order, axis=1).astype(np.uint8)
    ends = np.column_stack([a[:, 1:] != a[:, :-1], np.ones(len(y), bool)])
    return z, ends


def weights(ends, k):
    last = np.flatnonzero(ends)
    width = np.diff(np.r_[-1, last])
    x = (last % SIZE)+1
    mass = (x/SIZE)**k-((x-width)/SIZE)**k
    return np.repeat(mass/width, width).reshape(ends.shape)


def candidates(y, ends, seed, extra=0):
    """Local alternatives, emphasizing swaps at the upper tail with controls."""
    rng = np.random.default_rng(seed)
    alt, row = [], []
    for r, (label, eq) in enumerate(zip(y, ends)):
        if label.min() == label.max() or eq.sum() <= 1:
            continue
        # Consistent shuffling before constructing alternatives never changes
        # the number of correct labels assigned to each original score.
        counts = np.flatnonzero(eq)
        start = np.r_[0, 1+counts[:-1]]
        keys = {np.add.reduceat(label, start).tobytes()}
        def keep(z):
            key = np.add.reduceat(z, start).tobytes()
            if key not in keys:
                assert z.sum() == label.sum()
                row.append(r)
                alt.append(z.copy())
                keys.add(key)
        for t in (1, 3, 6):
            for bit in (0, 1):
                z = label.copy()
                a = np.flatnonzero(z[-t:] != bit)+SIZE-t
                b = np.flatnonzero(z[:-t] == bit)
                count = min(len(a), len(b))
                if not count:
                    continue
                pick = rng.choice(b, size=count, replace=False)
                z[a[-count:]] = bit
                z[pick] = 1-bit
                keep(z)
        # Local changes that preserve the number of correct answers in a
        # terminal window. They affect very high budgets disproportionately.
        for t in (5, 12, 25, 50):
            part = label[-t:]
            if part.min() == part.max():
                continue
            z = label.copy()
            z[-t:] = np.sort(part)
            keep(z)
            z[-t:] = np.sort(part)[::-1]
            keep(z)
        for bit in (0, 1):
            for count in (1, 3):
                a = np.flatnonzero(label != bit)
                b = np.flatnonzero(label == bit)
                cnt = min(count, len(a), len(b))
                z = label.copy()
                z[a[-cnt:]], z[b[-cnt:]] = bit, 1-bit
                keep(z)
        for t in [12, 40, 100]:
            z = label.copy()
            rng.shuffle(z[-t:])
            keep(z)
        # Sparse random swaps give directions that change non-tail laws.
        for j in range(4+extra):
            z = label.copy()
            n = min(rng.choice([1, 2, 4]), sum(z == 0), sum(z == 1))
            one = rng.choice(np.flatnonzero(z), size=n, replace=False)
            zero = rng.choice(np.flatnonzero(1-z), size=n, replace=False)
            z[one] = 0
            z[zero] = 1
            keep(z)
    return np.asarray(alt), np.asarray(row)


class Library:
    def __init__(self, labels, scores, seed=6224, extra=0):
        start = time.perf_counter()
        y, ends = rank_arrays(labels, scores)
        self.n = len(y)
        z, row = candidates(y, ends, seed, extra)
        self.y, self.z, self.row, self.ends = y, z, row, ends
        self.original = wordlaw(y, ends)
        self.diff = wordlaw(z, ends[row])-self.original[row]
        self.sizes = np.bincount(row, minlength=self.n)
        assert np.array_equal(self.diff.sum(1), np.zeros(len(z), dtype=np.int64))
        assert np.max(abs(self.original[:, 1::2].sum(1)/TOTAL-(y*weights(ends, 8)).sum(1))) < 1e-13
        self.latency = time.perf_counter()-start

    def accuracy(self, k):
        w = weights(self.ends, k)
        raw = (w*self.y).sum(1)
        return raw.mean(), (self.z*w[self.row]).sum(1)-raw[self.row]

    def prepare(self):
        start = time.perf_counter()
        raw = self.diff[:, KEEP].astype(float)/TOTAL
        scale = np.maximum(1e-16, np.linalg.norm(raw, axis=0))
        # Orthogonal rows avoid sending a very ill-conditioned equality to
        # a floating-point LP. All conclusions require separate verification.
        q, r = np.linalg.qr(raw/scale, mode='reduced')
        u, s, vh = svd(r, full_matrices=False)
        rank = int(sum(s > s[0]*1e-12))
        self.eq = np.ascontiguousarray((q@u[:, :rank]).T)
        self.rank = rank
        self.cond = s[0]/s[rank-1]
        self.ub = sparse.csc_matrix((np.ones(len(self.row)), (self.row, np.arange(len(self.row)))),
                                    shape=(self.n, len(self.row)))
        print('INPUT q', self.n, 'mutable', sum(self.sizes > 0), 'alternatives', len(self.row),
              'rank', rank, 'condition', self.cond, 'build', self.latency, 'whiten', time.perf_counter()-start)

    def optimize(self, k, method='highs-ipm', seconds=60):
        base, _ = self.accuracy(DEPTH)
        target, delta = self.accuracy(k)
        sign = np.sign(target-base)
        start = time.perf_counter()
        res = linprog(sign*delta, A_eq=self.eq, b_eq=np.zeros(self.rank), A_ub=self.ub,
                      b_ub=np.ones(self.n), bounds=(0, None), method=method,
                      options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9,
                               'ipm_optimality_tolerance': 1e-9, 'time_limit': float(seconds)})
        latency = time.perf_counter()-start
        r = dict(K=k, initial=target-base, rank=self.rank, cpu_s=latency,
                 candidates=len(self.row), success=int(res.success), opposite=0, alternative=None)
        print('LP status', res.message, 'seconds', latency)
        if not res.success:
            return r, None
        x = np.clip(res.x, 0., 1.)
        used = np.flatnonzero(x > 1e-10)
        other = target-base + delta@x/self.n
        r.update(alternative=other, opposite=int(other*sign < 0))
        diff = self.diff.T@x/(self.n*TOTAL)
        if len(used):
            a = self.eq[:, used]
            s = np.linalg.svd(a, compute_uv=False)
            rk = sum(s > np.max(s)*1e-12)
            print('CHECK support', len(used), 'range', x[used].min(), x[used].max(), 'rank', rk,
                  'condition', s[0]/s[rk-1], 'word_maxabs', np.max(abs(diff)),
                  'tv', abs(diff).sum()/2)
        return r, x

    def approximate(self, k, margin=.005, seconds=45):
        """Weighted Chebyshev distance to an alternative with nonzero margin.

        A search heuristic only. Round the final weights to feasible dyadic
        probabilities and verify the exact resulting affinity independently.
        """
        start = time.perf_counter()
        base, _ = self.accuracy(DEPTH)
        target, delta = self.accuracy(k)
        sign = np.sign(target-base)
        # Per-question independent choices impose a cheap feasibility check.
        y = np.zeros(self.n)
        np.minimum.at(y, self.row, sign*delta)
        if abs(target-base)+y.mean() > -margin:
            print('NO available assignment can reach margin')
            return None
        # Center is the law of a random ranked word under the original population.
        p = np.sum(self.original.astype(float), axis=0)/(self.n*TOTAL)
        m = self.diff.T/(np.sqrt(np.maximum(p, 1e-12))[:, None]*TOTAL)
        laws = np.vstack([m, -m])
        A = sparse.bmat([[self.ub, None],
                         [sparse.csc_matrix(laws), sparse.csc_matrix(-np.ones((2*NT,1)))],
                         [sparse.csc_matrix(sign*delta[None,:]), None]], format='csc')
        b = np.r_[np.ones(self.n), np.zeros(2*NT), -(abs(target-base)+margin)*self.n]
        objective = np.r_[np.zeros(len(self.row)), 1.]
        res = linprog(objective, A_ub=A, b_ub=b, bounds=(0, None), method='highs-ds',
                      options={'time_limit': float(seconds), 'primal_feasibility_tolerance': 1e-8,
                               'dual_feasibility_tolerance': 1e-8})
        print('APPROX', res.message, 'seconds', time.perf_counter()-start)
        return np.clip(res.x[:-1], 0., 1.) if res.success else None
