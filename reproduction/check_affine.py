#!/usr/bin/env python3
"""Check affine one-label minimax MSE certificates for Delta = A_16 - A_8.

    python3 check_affine.py affine_certificates.json
    python3 check_affine.py --self-test

Keep check_depths.py beside this file. Python 3.9+ standard library only.
Compare every common depth d=1,...,4800 under a generation budget of
4800, first uncapped and then with at most 300 labels. Procedures are
nonadaptive and label-affine with one rank query per independent slate.
The separate short-log calculation uses d=8 and n=500.

For the dual witness h, the target on the two alternatives is +/-m,
m = integral(g*h)/2. The checked rank means of the signed labels have
magnitude at most e. The affine lower bound is m^2(1-e^2)/(1+(n-1)e^2).
The upper witness estimates Delta by alpha*S/2 times the mean signed
vote. We maximize its risk bound over the absolute vote mean in [0,1].
All comparisons use rational MSE in accuracy units squared. Only the
display takes square roots and converts to percentage points.

Exit 0 certifies a unique optimum in both menus (or passes self-tests).
Exit 1 indicates an invalid input or failed arithmetic check. Exit 2
indicates valid bounds that leave at least one optimum unresolved.
"""
import argparse
import csv
from fractions import Fraction as Q
from math import isqrt
import sys

import check_depths as base


G, CAP, L, K, STOP = 4800, 300, 8, 16, 48
GRID, UNIT, EPS = 2**30, 10**11, 10**8
SHALLOW, CAPPED, SHORT = ("shallow_bound", 8), ("capped_bound", 15), ("short", 8)
EXPECTED = {("depth", d): G//d for d in range(L, STOP)}
EXPECTED.update({SHALLOW: G, CAPPED: CAP, SHORT: 500})
TOP = {"G", "depth_min", "depth_stop", "designs"}
ROW = set("tag d L K n E C runs grid denom eps_denom scale lower alpha".split())
require = base.require


def check_conventions():
    require((base.G, base.CAP, base.L, base.K, base.STOP,
             base.GRID, base.UNIT, base.EPS) ==
            (G, CAP, L, K, STOP, GRID, UNIT, EPS),
            "incompatible check_depths.py constants")


def affine_lower(m, e, n):
    """m is a half-contrast, not a risk. The certificate uses e exactly."""
    m, e = Q(m), Q(e)
    require(0 <= e <= 1 and n >= 1, "invalid lower-bound parameters")
    return m*m*(1-e*e)/(1+(n-1)*e*e)


def quadratic(R, S, alpha, n):
    """Exact maximum of [(R+t*u)^2+q*(1-u^2)]/4 for u in [0,1]."""
    R, S, alpha = Q(R), Q(S), Q(alpha)
    require(R >= 0 and S > 0 and 0 < alpha <= 1 and n >= 1,
            "invalid upper-bound parameters")
    t = S*(1-alpha)
    q = (alpha*S)**2/n
    candidates = [R*R+q, (R+t)**2]
    # Only a concave quadratic with vertex strictly inside can improve.
    if 0 < R*t < q-t*t:
        u = R*t/(q-t*t)
        candidates.append((R+t*u)**2 + q*(1-u*u))
    return max(candidates)/4


def primal(row):
    """Integrate |UNIT*g - B*C| and scale the enclosure back to R."""
    c, d = row["C"], row["d"]
    require(type(c) is list and len(c) == d and any(c) and
            all(type(w) is int and abs(w) <= 100*UNIT for w in c),
            "invalid signed coefficients")
    alpha = base.rational(row["alpha"])
    require(0 < alpha <= 1, "alpha outside (0,1]")
    p = [0]*max(d, K)
    p[K-1], p[L-1] = K*UNIT, -L*UNIT
    for w, b in zip(c, base.densities(d)):
        for i, x in enumerate(b):
            p[i] -= w*x
    low, high = base.absolute_integral(p, depth=22)
    require(0 <= low <= high, "invalid residual enclosure")
    # Monotone in R at every u, since t,u,R are nonnegative.
    return quadratic(high/UNIT, Q(sum(map(abs, c)), UNIT), alpha, row["n"])


def verify_row(row, key):
    tag, d = key
    n = EXPECTED[key]
    require(row["tag"] == tag, "wrong design tag")
    base.integer_fields(row, d=d, L=L, K=K, n=n, grid=GRID,
                        denom=UNIT, eps_denom=EPS)
    E = row["E"]
    require(type(E) is int and 0 <= E <= EPS, "invalid bias numerator")
    e = Q(E, EPS)
    # dual() checks every step, the scale, all rank moments and the exact
    # reported integral. No majority-tail bracket or E-1 adjustment here.
    m, _ = base.dual(row, e)
    lo = affine_lower(m, e, n)
    hi = primal(row)
    require(0 <= lo <= hi, "inconsistent affine MSE bounds")
    return lo, hi


def verify_designs(obj):
    check_conventions()
    require(type(obj) is dict and set(obj) == TOP, "unexpected top-level fields")
    base.integer_fields(obj, G=G, depth_min=L, depth_stop=STOP)
    rows = obj["designs"]
    require(type(rows) is list and len(rows) == len(EXPECTED), "wrong design count")
    bounds = {}
    for row in rows:
        require(type(row) is dict and set(row) == ROW and
                type(row["tag"]) is str and type(row["d"]) is int,
                "bad design fields")
        key = row["tag"], row["d"]
        require(key in EXPECTED and key not in bounds, "unknown or duplicate design")
        try:
            bounds[key] = verify_row(row, key)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
    require(set(bounds) == set(EXPECTED), "incomplete design menu")
    return bounds


def deep_lower():
    # With v=u^8, g du=(2v-1)dv. By symmetry about v=1/2 the half
    # absolute integral is the area of a triangle of base 1/2, height 1.
    # h=e sign(g) is feasible for every rank density. Work with e^2
    # directly so no approximation to the irrational height is needed.
    require(K == 2*L and G//STOP == 100, "bad deep regime")
    n = G//STOP
    e2 = Q(1, 11)
    m2 = e2*Q(1, 4)**2
    lower = m2*(1-e2)/(1+(n-1)*e2)
    require(lower == Q(1, 1936), "deep bound mismatch")
    return lower


def menu(bounds, cap):
    """One interval per feasible d. None means no upper witness supplied."""
    require(cap in (G, CAP), "unknown budget")
    deep = deep_lower()
    result = {}
    for d in range(1, G+1):
        n = min(cap, G//d)
        if d >= STOP:
            require(1 <= n <= 100, "deep query count")
            result[d] = (deep, None)
        elif cap == CAP and d <= CAPPED[1]:
            require(n == EXPECTED[CAPPED], "capped query count")
            # At d=15 itself the capped witness is feasible in both directions.
            lo, hi = bounds[CAPPED]
            result[d] = (lo, hi if d == CAPPED[1] else None)
        elif d < L:
            require(n <= EXPECTED[SHALLOW], "shallow query count")
            result[d] = (bounds[SHALLOW][0], None)
        else:
            require(n == EXPECTED["depth", d], "wrong number of queries")
            result[d] = bounds["depth", d]
    return result


def ranking(intervals):
    """Bound the first two order statistics, allowing overlapping intervals."""
    lows = sorted((lo, d) for d, (lo, hi) in intervals.items())
    highs = sorted((hi, d) for d, (lo, hi) in intervals.items() if hi is not None)
    require(len(highs) >= 2, "need upper bounds for two depths")
    best = (lows[0][0], highs[0][0])
    second = (lows[1][0], highs[1][0])
    # A unique first or second place requires strict separation. With a
    # certified winner, the remaining minimum is the runner-up.
    possible = [d for lo, d in lows if lo <= best[1]]
    winner = possible[0] if len(possible) == 1 else None
    runners = [d for lo, d in lows if d != winner and lo <= second[1]]
    runner = runners[0] if winner is not None and len(runners) == 1 else None
    return best, second, winner, runner, possible, runners

def display(x, up=False):
    """Outward rounding of sqrt(MSE) to percentage points by integer arithmetic."""
    require(x >= 0, "negative MSE")
    places = 10**12
    a = x.numerator*(100*places)**2
    b = x.denominator
    z = isqrt(a//b)
    if up and z*z*b != a:
        z += 1
    return f"{z//places}.{z%places:012d}"


def interval(pair):
    lo, hi = pair
    return f"[{display(lo)}, {display(hi, True)}] pp"


def ranges(depths):
    """Compact representation of an exact set of candidate depths."""
    a = sorted(depths)
    start = end = a[0]
    terms = []
    for d in a[1:]:
        if d != end+1:
            terms.append(str(start) if start == end else f"{start}-{end}")
            start = d
        end = d
    terms.append(str(start) if start == end else f"{start}-{end}")
    return ", ".join(terms)


def report_menu(bounds, cap):
    entries = menu(bounds, cap)
    best, second, winner, runner, possible, runners = ranking(entries)
    label = "Uncapped" if cap == G else "Cap of 300 labels"
    if winner is None:
        print(f"{label}: optimum {interval(best)}, unresolved depths {ranges(possible)}")
        print(f"  Second-smallest risk {interval(second)}, depth unresolved")
        return None
    n = min(cap, G//winner)
    require(entries[winner] == best, "winner interval mismatch")
    print(f"{label}: unique optimum d={winner}, n={n}, {interval(best)} "
          f"({G-winner*n} unused scores)")
    if runner is None:
        print(f"  Runner-up {interval(second)}, unresolved depths {ranges(runners)}")
    else:
        require(entries[runner] == second, "runner-up interval mismatch")
        print(f"  Unique runner-up d={runner}, n={min(cap,G//runner)}, {interval(second)}")
    require(best[1] < second[0], "no strict gap to every rival")
    gap = Q(display(second[0])) - Q(display(best[1], True))
    if gap > 0:
        # display() takes a squared proportion as input. This gap is in pp.
        print(f"  RMSE gap to every rival >= {display((gap/100)**2)} pp")
    return winner


def check_table(obj, bounds, path):
    """Require the CSV probabilities and decision parameters to match the proofs."""
    rows = {(r["tag"], r["d"]): r for r in obj["designs"]}
    seen = set()
    with open(path, encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            key = r["tag"], int(r["d"])
            require(key in rows and key not in seen, "missing or duplicate design")
            seen.add(key)
            proof = rows[key]
            lo, hi = bounds[key]
            saved = Q(r["certified_upper_sq"])
            require(int(r["n"]) == proof["n"] and Q(r["certified_lower_sq"]) == lo,
                    "wrong sample size or dual bound")
            # The optimizer and checker split the residual polynomial differently.
            # Only the latter's independent upper enclosure is needed for validity.
            require(hi <= saved <= hi+Q(1, 10**10), "upper bound too small or too loose")
            require(Q(r["alpha"]) == Q(proof["alpha"]) and
                    Q(r["S"]) == Q(sum(map(abs, proof["C"])), UNIT) and
                    Q(r["e"]) == Q(proof["E"], EPS), "incorrect estimator parameters")
            x, y = Q(r["lo"]), Q(r["hi"])
            tol = Q(1, 10**16)
            require(0 < x <= y and (x-tol)**2 <= lo <= (x+tol)**2 and
                    (y-tol)**2 <= saved <= (y+tol)**2 and
                    abs(y-x-Q(r["width"])) <= 2*tol, "incorrect displayed RMSE")
    require(seen == set(rows), "incomplete CSV")


def verify(obj, path=None):
    bounds = verify_designs(obj)
    if path:
        check_table(obj, bounds, path)
    # A deeper design with enough independent slates can ignore extra slates
    # and simulate the requested ranks by uniformly subsampling each slate.
    # Both operations preserve the nonadaptive label-affine procedure class.
    base.check_simulation(SHALLOW[1])
    base.check_simulation(CAPPED[1])
    print(f"Verified {len(bounds)} designs. All intervals are minimax RMSE in percentage points.")
    print(f"Uncapped d<8 >= {display(bounds[SHALLOW][0])} pp, "
          f"capped d<=15 >= {display(bounds[CAPPED][0])} pp, "
          f"both d>=48 >= {display(deep_lower())} pp")
    print(f"Short log d=8, n=500: {interval(bounds[SHORT])}")
    for d in (16, 24, 25):
        print(f"Both menus d={d}, n={G//d}: {interval(bounds['depth', d])}")
    winners = [report_menu(bounds, cap) for cap in (G, CAP)]
    if None in winners:
        print("INCONCLUSIVE: some valid bounds overlap at the optimum")
        return False
    print("PASS: strict common-depth optima certified over every d from 1 to 4800")
    return True


def self_test():
    check_conventions()
    require(quadratic(Q(1,4), 1, Q(3,4), 3) == Q(9,128), "interior peak")
    require(quadratic(0, 1, 1, 4) == Q(1,16), "left endpoint")
    require(quadratic(Q(1,4), 1, Q(1,2), 2) == Q(9,64), "right endpoint")
    require(quadratic(0, 1, Q(1,2), 1) == Q(1,16), "constant quadratic")
    require(display(Q(1,16)) == display(Q(1,16), True) == "25.000000000000",
            "exact square rounding")
    x = deep_lower()
    require((Q(display(x))/100)**2 < x < (Q(display(x, True))/100)**2,
            "outward rounding")

    # One top-rank coefficient at d=16 leaves residual -8*u^7.
    # The half-scaled dual jumps from -1/2 to 1/2 at u=1/2.
    row = dict(tag="depth", d=K, L=L, K=K, n=CAP, E=EPS//2,
               grid=GRID, denom=UNIT, eps_denom=EPS, alpha="1",
               runs=[[GRID//2,-UNIT], [GRID,UNIT]], C=[0]*(K-1)+[UNIT],
               scale="1/2", lower="255/131072")
    key = ("depth", K)
    lo, hi = verify_row(row, key)
    require(lo == Q(255,131072)**2 * Q(3, CAP+3) and hi == Q(CAP+1,4*CAP),
            "synthetic dual and primal check")
    for bad in (dict(alpha="0"), dict(alpha="4/3"), dict(E=0), dict(E=True),
                dict(lower="1/2"), dict(n=CAP+1), dict(C=[0]*K)):
        try:
            verify_row(dict(row, **bad), key)
        except ValueError:
            continue
        raise ValueError("invalid witness accepted")

    # Synthetic minima differ between the two budgets. Touching brackets
    # must not certify a unique optimum or a unique runner-up.
    bounds = {k: (Q(1,2500), Q(1,2400)) for k in EXPECTED}
    bounds["depth", 10] = (Q(1,6000), Q(1,5500))
    bounds["depth", 23] = (Q(1,5000), Q(1,4800))
    bounds["depth", 26] = (Q(1,4000), Q(1,3800))
    require(ranking(menu(bounds, G))[2:4] == (10, 23), "uncapped ranking")
    require(ranking(menu(bounds, CAP))[2:4] == (23, 26), "capped ranking")
    for cap in (G, CAP):
        intervals = menu(bounds, cap)
        require(set(intervals) == set(range(1,G+1)), "missing depths")
        edge = 8 if cap == G else 15
        direct = set(range(edge, STOP))
        require({d for d, (_, hi) in intervals.items() if hi is not None} == direct,
                "upper witness at wrong depth")
        require(intervals[edge-1][1] is None and intervals[STOP] == (x, None),
                "invalid boundary case")
    bounds["depth", 26] = (Q(1,4800), Q(1,3800))
    require(ranking(menu(bounds, CAP))[2] is None, "ambiguous minimum")
    require(ranking(menu(bounds, G))[3] is None, "ambiguous runner-up")
    print("PASS: synthetic checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("certificate", nargs="?", help="affine_certificates.json")
    parser.add_argument("--csv", help="also check the displayed affine.csv results")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test == bool(args.certificate) or (args.self_test and args.csv):
        parser.error("provide a certificate or --self-test")
    try:
        if args.self_test:
            self_test()
            return 0
        return 0 if verify(base.read_json(args.certificate), args.csv) else 2
    except (OSError, ValueError, ArithmeticError, RecursionError, KeyError, TypeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
