#!/usr/bin/env python3
"""Verify the finite one-label depth comparison, using Python 3.9+ stdlib.

    python3 check_depths.py common_certificates.json [--csv common_depth.csv]
    python3 check_depths.py --self-test

One common integer depth, fresh iid questions, one rank query per slate,
G=4800 generations, with or without a hard cap of 300 queries. The target
is A_16 - A_8, two-sided decision at 5% error with fair majority ties.

For each depth, the proof uses the design identity: a primal c suffices
at (integral |g-Bc| + e_plus * norm1(c))/2. A bounded dual h with every
absolute rank moment <= e_minus gives a lower bound integral g*h/2.
Indeed worlds (1 +/- h)/2 can be simulated from independent coins of
bias +/- e_minus even under adaptive rank queries. We check their exact
majority error at the two adjacent bias endpoints. All proof comparisons
use integers and fractions, independent of reported decimal roundings.
"""
import argparse
import csv
from fractions import Fraction as Q
from functools import lru_cache
import json
from math import comb, lcm
import re
import sys
from time import process_time

G, CAP, L, K, STOP = 4800, 300, 8, 16, 48
GRID, UNIT, EPS = 2**30, 10**11, 10**8
SHALLOW, CAPPED = ("shallow_bound", 8), ("capped_bound", 15)
EXPECTED = {("depth", d): G//d for d in range(L, STOP)}
EXPECTED.update({SHALLOW: G, CAPPED: CAP})
TOP = set("G depth_min depth_stop tail_E tail_low tail_high deep_lower "
          "rival_lower winner cap_rival cap_winner designs".split())
ROW = set("tag d L K n E C runs grid denom eps_denom tail_low tail_high lower upper scale".split())
COLUMNS = "tag d n unused lower upper width exact e residual amplitude scale".split()


def require(test, message):
    if not test:
        raise ValueError(message)


def unique(pairs):
    obj = {}
    for k, v in pairs:
        require(k not in obj, "duplicate JSON field")
        obj[k] = v
    return obj


def bad_number(token):
    raise ValueError("expected integer JSON numbers or quoted rational strings")


def read_json(path):
    with open(path, "rb") as f:
        raw = f.read(2**20 + 1)
    require(len(raw) <= 2**20, "oversized certificate")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                      parse_float=bad_number, parse_constant=bad_number)


def rational(s):
    require(type(s) is str and len(s) <= 2048 and
            re.fullmatch(r"[0-9]+(?:/[1-9][0-9]*)?", s), "invalid nonnegative rational")
    return Q(s)


def decimal(s):
    require(type(s) is str and len(s) <= 100 and
            re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,2})?", s),
            "malformed decimal")
    return Q(s)


def integer_fields(obj, **fields):
    for k, v in fields.items():
        require(type(obj[k]) is int and obj[k] == v, "bad " + k)


def coin(n, E, base=EPS):
    """Exact lower tail including half of a tie, using common denominator."""
    success, failure = base + E, base - E
    term = failure**n
    twice = 2*term
    for j in range(1, n//2 + 1):
        # The quotient is exactly C(n,j) success**j failure**(n-j).
        term, rem = divmod(term * ((n-j+1)*success), j*failure)
        require(rem == 0, "nonintegral binomial recurrence")
        twice += term if 2*j == n else 2*term
    return twice, 2*(2*base)**n


def bracket(n, E, obj):
    require(type(E) is int and 1 < E < EPS, "invalid bias numerator")
    for x, key in ((E-1, "tail_low"), (E, "tail_high")):
        a, b = coin(n, x)
        require((20*a > b) == (x == E-1), "failed 5% coin bracket")
        # The quoted directed decimals are diagnostics only.
        t = decimal(obj[key])
        require(abs(a*t.denominator - b*t.numerator)*10**36 <= b*t.denominator,
                "inconsistent " + key)
    return Q(E-1, EPS), Q(E, EPS)


@lru_cache(None)
def densities(d):
    """Power coefficients of d*C(d-1,j)*x**j*(1-x)**(d-1-j), zero-based."""
    return tuple(tuple([0]*j + [d*comb(d-1, j)*comb(d-1-j, i)*(-1)**i
                                  for i in range(d-j)]) for j in range(d))


def check_simulation(deep):
    """Lift any query of a smaller depth to one randomized rank at deep.

    A uniform k-subset of an iid slate has the k-draw law. The number of
    subsets with rank i at position j is C(j,i) C(deep-1-j,k-1-i).
    Verify every mixture as a polynomial identity, including normalization.
    """
    basis = densities(deep)
    for k in range(1, deep):
        for i, short in enumerate(densities(k)):
            weights = [comb(j, i)*comb(deep-1-j, k-1-i) for j in range(deep)]
            count = comb(deep, k)
            require(sum(weights) == count, "invalid rank lift probabilities")
            for t in range(deep):
                value = sum(w*b[t] for w, b in zip(weights, basis))
                require(value == (count*short[t] if t < k else 0), "rank lift failed")


def moments(runs, m):
    """Integrate the dual against powers x**i, returning one common denominator."""
    require(type(runs) is list and 1 <= len(runs) <= 1024, "invalid run count")
    totals, left = [0]*m, 0
    for pair in runs:
        require(type(pair) is list and len(pair) == 2 and all(type(x) is int for x in pair),
                "invalid dual step")
        right, h = pair
        require(left < right <= GRID and abs(h) <= UNIT, "invalid endpoint or height")
        x = y = 1
        for i in range(m):
            x *= right
            y *= left
            totals[i] += h * (x-y)
        left = right
    require(left == GRID, "incomplete dual partition")
    common = lcm(*range(1, m+1))
    nums = [a * (common//(i+1)) * GRID**(m-1-i) for i, a in enumerate(totals)]
    return nums, UNIT * common * GRID**m


def dual(row, lo):
    d = row["d"]
    nums, den = moments(row["runs"], max(d, K))
    z = [sum(a*x for a, x in zip(b, nums)) for b in densities(d)]
    scale = rational(row["scale"])
    require(0 < scale <= 1 and all(abs(v)*scale <= den*lo for v in z),
            "dual constraints violated")
    value = Q(K*nums[K-1] - L*nums[L-1], 2*den)
    lower = value*scale
    require(lower == rational(row["lower"]) and lower > 0, "different dual lower bound")
    return lower, scale


def absolute_integral(p, depth=22):
    """Exact dyadic enclosures for integral |P| of an integer power polynomial.

    Convert t**i to degree-r Bernstein coefficients C(j,i)/C(r,i).
    A degree-r control vector z bounds the integral between |sum z|/(r+1)
    and sum |z|/(r+1). Split mixed-sign intervals at 1/2. All nodes at a
    given level have the same denominator. No floating point or truncation.
    """
    r = len(p)-1
    den = lcm(*(comb(r, i) for i in range(r+1)))
    c = [x*(den//comb(r, i)) for i, x in enumerate(p)]
    z = [sum(c[i]*comb(j, i) for i in range(j+1)) for j in range(r+1)]

    def visit(v, remaining):
        low, high = abs(sum(v)), sum(map(abs, v))
        if high == low or not remaining:
            shift = (r+1)*remaining
            return low << shift, high << shift
        # Child coefficients accumulate denominators 2**r. The interval
        # length gives another 2, so each split contributes r+1 bits.
        left, right = [], []
        for k in range(r, -1, -1):
            left.append(v[0] << k)
            right.append(v[-1] << k)
            v = [x+y for x, y in zip(v, v[1:])]
        a, b = visit(left, remaining-1)
        c1, d1 = visit(right[::-1], remaining-1)
        return a+c1, b+d1

    low, high = visit(z, depth)
    divisor = (den*(r+1)) << ((r+1)*depth)
    return Q(low, divisor), Q(high, divisor)


def primal(row, hi):
    d, c = row["d"], row["C"]
    require(type(c) is list and len(c) == d and any(c) and
            all(type(x) is int and abs(x) <= 100*UNIT for x in c), "bad primal vector")
    p = [0]*max(d, K)
    p[K-1], p[L-1] = K*UNIT, -L*UNIT
    for w, b in zip(c, densities(d)):
        for i, x in enumerate(b):
            p[i] -= w*x
    a, b = absolute_integral(p)
    amp = Q(sum(map(abs, c)), UNIT)
    penalty = hi*amp/2
    upper = b/(2*UNIT) + penalty
    saved = rational(row["upper"])
    require(upper <= saved <= a/(2*UNIT) + penalty + Q(1, 10**7),
            "reported upper not certified or too loose")
    return upper, amp


def verify_row(row, key):
    tag, d = key
    n = EXPECTED[key]
    integer_fields(row, d=d, L=L, K=K, n=n, grid=GRID, denom=UNIT, eps_denom=EPS)
    lo, hi = bracket(n, row["E"], row)
    lower, scale = dual(row, lo)
    upper, amp = primal(row, hi)
    require(0 < lower <= upper < Q(1, 4) and upper-lower < Q(1, 10**6),
            "invalid or insufficiently tight bracket")
    # CSV 'exact' denotes the zero-residual estimator at e_plus, not the optimum.
    exact = None
    if d >= K:
        signed = [Q(comb(j, K-1), comb(d, K)) - Q(comb(j, L-1), comb(d, L))
                  for j in range(d)]
        exact = hi*sum(map(abs, signed))/2
    saved = rational(row["upper"])
    fields = dict(n=n, unused=G%d, lower=lower, upper=saved, width=saved-lower,
                  exact=exact, e=hi, residual=saved-hi*amp/2, amplitude=amp, scale=scale)
    return (lower, upper), fields


def check_csv(path, expected):
    seen = set()
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f, strict=True)
        require(rows.fieldnames == COLUMNS, "unexpected CSV header")
        for row in rows:
            require(None not in row and None not in row.values(), "malformed CSV row")
            key = row["tag"], int(row["d"])
            require(key in expected and key not in seen, "unknown or duplicate CSV design")
            seen.add(key)
            for k, v in expected[key].items():
                good = row[k] == "" if v is None else abs(decimal(row[k])-v) <= Q(1, 10**15)
                require(good, f"CSV mismatch for {key} in {k}")
    require(seen == set(expected), "missing CSV design")


def display(x, up=False):
    """Outward decimal rounding of a nonnegative proportion to percentage points."""
    n, r = divmod(x.numerator * 100 * 10**10, x.denominator)
    n += int(up and r != 0)
    return f"{n//10**10}.{n%10**10:010d}"


def verify(obj, csv_path=None):
    require(type(obj) is dict and set(obj) == TOP, "unexpected top-level fields")
    integer_fields(obj, G=G, depth_min=L, depth_stop=STOP, winner=25, cap_winner=25)
    require(type(obj["designs"]) is list and len(obj["designs"]) == len(EXPECTED),
            "wrong design count")
    bounds, reports = {}, {}
    for row in obj["designs"]:
        require(type(row) is dict and set(row) == ROW and type(row["tag"]) is str
                and type(row["d"]) is int, "bad design fields")
        key = row["tag"], row["d"]
        require(key in EXPECTED and key not in bounds, "unknown or duplicate design")
        try:
            bounds[key], reports[key] = verify_row(row, key)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
    require(set(bounds) == set(EXPECTED), "incomplete depth menu")
    if csv_path:
        check_csv(csv_path, reports)

    # A stronger experiment can ignore extra slates and simulate smaller ranks.
    check_simulation(SHALLOW[1])
    check_simulation(CAPPED[1])
    require(G//STOP == 100 and CAP >= 100, "bad deep cutoff")
    lo, _ = bracket(100, obj["tail_E"], obj)
    # h = lo*sign(g) is feasible at EVERY depth. With v=u**8, g du =
    # (2v-1)dv, so integral |g|/2 = 1/4. At most 100 labels at d>=48.
    deep = lo/4
    require(deep == rational(obj["deep_lower"]), "bad deep bound")

    a, b = bounds["depth", 25]
    require(G//25 == 192 <= CAP and G % 25 == 0, "winner not feasible")
    lines = []
    for cap, field in ((G, "rival_lower"), (CAP, "cap_rival")):
        rivals = []
        for d in range(1, G+1):
            if d == 25:
                continue
            n = min(cap, G//d)
            if d >= STOP:
                require(n <= 100, "too many deep queries")
                lower = deep
            elif cap == CAP and d <= CAPPED[1]:
                require(n <= EXPECTED[CAPPED], "cap simulation failed")
                lower = bounds[CAPPED][0]
            elif d < L:
                require(n <= EXPECTED[SHALLOW], "shallow simulation failed")
                lower = bounds[SHALLOW][0]
            else:
                require(n == EXPECTED["depth", d], "wrong slate count")
                lower = bounds["depth", d][0]
            rivals.append((lower, d))
        best, rival = min(rivals)
        require(best > b, "strict optimality not established")
        require(best == rational(obj[field]), "inconsistent rival bound")
        label = "300 labels" if cap == CAP else "one label per slate"
        lines.append(f"{label}: every rival >= {display(best)} pp "
                     f"(smallest lower bound at d={rival}), gap >= {display(best-b)} pp")
    print("Verified 42 designs and 43 exact 5% majority brackets" +
          (" and CSV summaries" if csv_path else ""))
    print(f"Uncapped d<8 >= {display(bounds[SHALLOW][0])} pp, "
          f"capped d<=15 >= {display(bounds[CAPPED][0])} pp, "
          f"either d>=48 >= {display(deep)} pp")
    for d in (24, 25, 26):
        lower, upper = bounds["depth", d]
        print(f"d={d}, n={G//d}: [{display(lower)}, {display(upper, True)}] pp")
    print(*lines, sep="\n")
    print("PASS: d=25 uniquely minimizes the common-depth margin under both budgets")


def self_test():
    require(Q(*coin(4, 1, 2)) == Q(*coin(3, 1, 2)) == Q(5, 32), "fair tie")
    require(absolute_integral([-1, 2], 1) == (Q(1, 2), Q(1, 2)), "linear root")
    require(absolute_integral([1, -4, 4], 1) == (Q(1, 3), Q(1, 3)), "double root")
    numbers, den = moments([[GRID//2, -UNIT], [GRID, UNIT]], 3)
    require([Q(x, den) for x in numbers] == [0, Q(1, 4), Q(1, 4)], "power moments")
    for bad in ([[GRID-1, 1]], [[1, 0], [1, 2]], [[GRID, UNIT+1]], [[GRID, True]]):
        try:
            moments(bad, 3)
        except ValueError:
            continue
        raise ValueError("invalid dual accepted")
    check_simulation(4)
    print("PASS: synthetic checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("certificate", nargs="?")
    parser.add_argument("--csv", metavar="FILE", help="also cross-check the published summary CSV")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test == bool(args.certificate) or (args.self_test and args.csv):
        parser.error("provide a certificate [--csv FILE] or --self-test")
    start = process_time()
    try:
        if args.self_test:
            self_test()
        else:
            verify(read_json(args.certificate), args.csv)
    except (OSError, ValueError, ArithmeticError, RecursionError, csv.Error) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"CPU time {process_time()-start:.3f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
