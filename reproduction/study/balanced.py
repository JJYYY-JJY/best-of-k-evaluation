"""One-query votes with invariance to a baseline accuracy shift.

The oriented atom e_j-e_i spends two units of l1 norm. Unrestricted pairs
give the zero-sum class. Upward pairs give its monotonicity-preserving cone.
All certificate checks including the cone membership use rationals.
"""
from fractions import Fraction as Q
import numpy as np
from scipy.optimize import linprog
import frontier as f


def atoms(m, upward):
    return [(i, j) for i in range(m) for j in range(m) if i < j or (not upward and i > j)]


def check(m, L, K, E, upward, C, runs):
    assert sum(C) == 0 and len(C) == m and sum(map(abs, C))
    if upward:
        assert max(sum(C[:k]) for k in range(m+1)) == 0
    last = 0
    val = 0
    moment = [0]*m
    for i, (edge, h) in enumerate(runs):
        assert last < edge <= f.GRID and abs(h) <= f.COEF
        last = edge
        diff = h-(runs[i+1][1] if i+1 < len(runs) else 0)
        val += diff*(edge**K-edge**L*f.GRID**(K-L))
        for j, x in enumerate(f._cdf_ints(m, edge)):
            moment[j] += x*diff
    assert last == f.GRID
    peak = max(moment[j]-moment[i] for i, j in atoms(m, upward))
    contraction = min(Q(1), Q(2*E*f.GRID**m*f.COEF, f.EPS*peak)) if peak > 0 else Q(1)
    lower = Q(val, f.COEF*f.GRID**K)*contraction
    low, high = f.l1_box(*f.residual(m, L, K, C))
    upper = high+Q(E*sum(map(abs, C)), f.EPS*f.COEF)
    assert 0 < lower <= upper
    # E-1 and E bracket the required coin bias. At the smaller value
    # a further common scaling of the dual preserves all constraints.
    return lower*Q(E-1, 2*E), upper/2, high/2


def fit(m, L, K, n, upward):
    E = f.coin_eps(n)
    links = atoms(m, upward)
    grid = 2048
    a = np.eye(m)
    con = np.asarray([a[j]-a[i] for i, j in links])
    edges = np.unique(np.rint(f.GRID*(.5-.5*np.cos(np.pi*np.arange(grid+1)/grid))).astype(np.int64))
    for it in range(4):
        x = edges/f.GRID
        B = np.diff(f.betacdf(m, x), axis=0).T
        g = np.diff(x**K-x**L)
        res = linprog(-g, A_ub=con@B, b_ub=np.full(len(links), 2*E/f.EPS),
                      bounds=(-1., 1.), method='highs-ds',
                      options={'dual_feasibility_tolerance': 1e-10, 'primal_feasibility_tolerance': 1e-10})
        if not res.success:
            raise ArithmeticError(res.message)
        h = res.x
        if it < 3:
            jumps = np.flatnonzero(np.abs(np.diff(h)) > 1e-8)+1
            bins = np.unique(np.r_[jumps-1, jumps, np.flatnonzero(abs(h) < 1-1e-7)])
            if not len(bins):
                break
            more = np.concatenate([np.rint(np.linspace(edges[i], edges[i+1], 11)).astype(np.int64)
                                   for i in bins])
            edges = np.unique(np.r_[edges, more])
    C = [0]*m
    for (i, j), price in zip(links, res.ineqlin.marginals):
        t = max(0, round(-float(price)*f.COEF))
        C[i] -= t
        C[j] += t
    runs = []
    for value, stop in zip(h, edges[1:], strict=True):
        level = round(float(np.clip(value, -1, 1))*f.COEF)
        if runs and runs[-1][1] == level:
            runs[-1][0] = int(stop)
        else:
            runs.append([int(stop), level])
    low, high, bias = check(m, L, K, E, upward, C, runs)
    assert high-low < Q(1, 100000)
    return dict(m=m, L=L, K=K, n=n, E=E, upward=upward, C=C, denom=f.COEF, runs=runs,
                lower=float(low), upper=float(high), bias=float(bias))
