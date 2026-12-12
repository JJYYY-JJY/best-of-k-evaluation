#!/usr/bin/env python3
"""Verify mixed-depth affine RMSE bounds with Python 3.11+ standard library.

    python3 check_price.py mixed_certificates.json [--csv mixed.csv]
    python3 check_price.py --self-test

The target is Delta=A16-A8. The comparison allows fixed mixed depths,
one rank query per independent slate, and nonadaptive label-affine estimates.
The dual profile bounds the information sum over any feasible schedule
by G*price + cap*offset. The primal schedule gives a feasible estimator.
The bounds do not certify optimality of any specific depth allocation.

All proofs use integers and fractions. Decimal CSV entries, when requested,
are consistency checks only. RMSE intervals are rounded outwards in percentage
points. No optimizer, study modules, or model outputs are needed.
"""
import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction as Q
import json
from math import isqrt
import re
import sys


G, L, K = 4800, 8, 16
GRID, UNIT = 2**30, 10**11
CAPS = (G, 300)
CSV_FIELDS = "cap used labels groups lower upper factor".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(obj, names, where):
    require(type(obj) is dict and set(obj) == set(names.split()),
            f"{where} must contain exactly {names}")


def integer(x, where, low, high):
    require(type(x) is int and low <= x <= high,
            f"{where} must be an integer in [{low}, {high}]")
    return x


def rational(s, where):
    require(type(s) is str and re.fullmatch(r"[0-9]+(?:/[1-9][0-9]*)?", s),
            f"{where} must be a quoted nonnegative integer or fraction")
    return Q(s)


def unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def reject_number(token):
    raise ValueError("use integer JSON numbers and quoted rationals")


def read_json(path):
    with open(path, encoding="utf-8") as src:
        return json.load(src, object_pairs_hook=unique, parse_float=reject_number,
                         parse_constant=reject_number)


def endpoint_powers(runs, degree):
    """Return P[i]=integral h d(x^i), all over one positive denominator."""
    require(type(runs) is list and runs, "empty or invalid dual runs")
    sums = [0]*(degree+1)
    left = peak = 0
    for k, pair in enumerate(runs):
        require(type(pair) is list and len(pair) == 2, f"malformed dual run {k}")
        right = integer(pair[0], f"run {k} endpoint", left+1, GRID)
        height = integer(pair[1], f"run {k} height", 1-UNIT, UNIT-1)
        peak = max(peak, abs(height))
        x = y = 1
        for i in range(1, degree+1):
            x *= right
            y *= left
            sums[i] += height*(x-y)
        left = right
    require(left == GRID, "dual partition does not reach 1")
    for i in range(1, degree):
        sums[i] *= GRID**(degree-i)
    return sums, UNIT*GRID**degree, peak


def beta_moments(powers, limit):
    """Yield (d,j,integer numerator) for every 1<=j<=d<limit.

    Apply the linear endpoint functional P[F]=integral h dF to the CDF
    F_dj = sum_{r=j}^d C(d,r) x^r (1-x)^(d-r). On pass k, col[j]
    equals P[x^j (1-x)^k] in common-denominator units. Differences add
    the next factor of (1-x). For fixed d the terms enter from r=d
    down to 1, giving all beta CDFs in quadratic time.
    """
    col = powers[:limit]
    tails = [0]*limit
    for k in range(limit-1):
        choose = 1
        for j in range(1, limit-k):
            d = j+k
            choose = choose*d//j  # C(j+k, k)
            tails[d] += choose*col[j]
            yield d, j, tails[d]
        col = [a-b for a, b in zip(col, col[1:])]


def dual(obj, cap):
    fields(obj, "limit runs price offset target lower_sq", "dual")
    limit = integer(obj["limit"], "limit", 1, G+1)
    price = rational(obj["price"], "price")
    offset = rational(obj["offset"], "offset")
    powers, den, peak = endpoint_powers(obj["runs"], max(K, limit-1))
    target = Q(powers[K]-powers[L], den)
    require(target > 0 and target == rational(obj["target"], "target"),
            "target mismatch, expected integral h d(x^16-x^8) without halving")

    def check_cost(d, magnitude, base, where):
        # With e=magnitude/base, cross-multiply e^2/(1-e^2) <= d*price+offset.
        cost = d*price+offset
        m2 = magnitude**2
        require(magnitude < base and
                m2*cost.denominator <= (base**2-m2)*cost.numerator,
                f"insufficient price at d={d}, {where}")

    maxima, ranks, totals = ([0]*limit for _ in range(3))
    count = 0
    for d, j, value in beta_moments(powers, limit):
        totals[d] += value
        if abs(value) > maxima[d]:
            maxima[d], ranks[d] = abs(value), j
        count += 1
    require(count == limit*(limit-1)//2, "incomplete rank coverage")
    for d in range(1, limit):
        require(totals[d] == d*powers[1], f"rank density sum failed at d={d}")
        check_cost(d, maxima[d], den, f"rank {ranks[d]}")
    # Each rank density integrates to one. The cost is nondecreasing.
    check_cost(limit, peak, UNIT, "supremum bound for all larger depths")
    lower = target**2/(4*(1+G*price+cap*offset))
    require(lower == rational(obj["lower_sq"], "lower_sq"),
            "lower_sq disagrees with the dual target and budget charges")
    return lower, count


def elevate(groups):
    """Integer density coefficients of g - sum B_d c_d at the highest depth.

    Lift by one degree at a time. A depth d-1 rank j contributes (d-j)/d
    to rank j and j/d to rank j+1 at depth d. Inject target and schedule
    coefficients as soon as their own depth is reached.
    """
    v = [0]
    scale = 1
    for d in range(1, max(K, max(groups))+1):
        if d > 1:
            nxt = [0]*d
            for j, value in enumerate(v, 1):
                nxt[j-1] += (d-j)*value
                nxt[j] += j*value
            v = nxt
            scale *= d
        if d == L:
            v[-1] -= scale*UNIT
        if d == K:
            v[-1] += scale*UNIT
        if d in groups:
            for i, x in enumerate(groups[d]):
                v[i] -= x*scale
    require(sum(v) == -scale*sum(sum(c) for c in groups.values()),
            "degree elevation changed the signed integral")
    return v, scale*UNIT


def bisect(v):
    """Dyadic de Casteljau subdivision with child controls scaled by 2^(D-1)."""
    left, right = [], []
    while v:
        shift = len(v)-1
        left.append(v[0] << shift)
        right.append(v[-1] << shift)
        v = [x+y for x, y in zip(v, v[1:])]
    return left, right[::-1]


def check_residual(v, den, claimed):
    """Match a direct or subdivided L1 upper bound, including interval lengths.

    The density basis sums to D and each density integrates to one.
    On a subinterval, absolute signed mass is a lower bound and absolute
    coefficient sum an upper bound. Preserve exact masses for pieces with
    one sign, subdividing only the other pieces.
    """
    D = len(v)
    pending, fixed = [v], 0
    for level in range(33):
        uncertain = []
        low = high = fixed
        for piece in pending:
            a, b = abs(sum(piece)), sum(map(abs, piece))
            low += a
            high += b
            if a == b:
                fixed += a
            else:
                uncertain.append(piece)
        if high*claimed.denominator == den*claimed.numerator:
            return level
        require(low*claimed.denominator <= den*claimed.numerator,
                f"residual too small at subdivision level {level}")
        require(high*claimed.denominator > den*claimed.numerator,
                f"residual exceeds the recomputed bound at level {level}, "
                "no exact match to the stated subdivision method")
        if level < 32:
            pending = [part for piece in uncertain for part in bisect(piece)]
            den <<= D
            fixed <<= D
    raise ValueError("residual unconfirmed through 32 dyadic subdivisions")


def maximize(R, terms):
    """Exact maximum over u_i in [0,1] for terms (a_i,b_i), before /4.

    Maximize 2t(R+sum a_i u_i)-t^2+sum b_i(1-u_i^2) jointly.
    For fixed t a positive-b term contributes b_i+t^2 a_i^2/b_i
    up to t=b_i/a_i and 2t a_i afterwards. Sweep those events,
    maintaining the polynomial constant + 2*linear*t + square*t^2.
    """
    R = Q(R)
    terms = [(Q(a), Q(b)) for a, b in terms]
    end = R + sum(a for a, b in terms)
    constant, linear, square = Q(0), R, Q(-1)
    changes = {end: []}
    for a, b in terms:
        if not b:  # zero multiplier, maximize at u=1
            linear += a
            continue
        constant += b
        square += a*a/b
        if a and b < a*end:
            changes.setdefault(b/a, []).append((a, b))
    best, arg = constant, Q(0)
    left = Q(0)
    for right in sorted(changes):
        points = [left, right]
        if square < 0 and left < -linear/square < right:
            points.append(-linear/square)
        for t in points:
            value = constant + t*(2*linear+square*t)
            if value > best:
                best, arg = value, t
        for a, b in changes[right]:
            constant -= b
            linear += a
            square -= a*a/b
        left = right

    # Independently substitute the maximizing u into the original objective.
    bias, variance = R, Q(0)
    for a, b in terms:
        u = min(Q(1), arg*a/b) if b else Q(1)
        bias += a*u
        variance += b*(1-u*u)
    require(bias == arg and best == bias**2+variance,
            "piecewise maximum failed direct substitution")
    return best


def primal(obj, cap):
    """Check independent groups and their signed-vote estimators.

    For group i with norm S_i, the estimate is alpha_i*S_i/2 times
    its mean signed vote. The normalized absolute vote mean is in [0,1].
    Only the residual calculation combines groups at the same depth.
    """
    fields(obj, "groups residual upper_sq", "primal")
    require(type(obj["groups"]) is list and obj["groups"], "empty or invalid groups")
    vectors, schedule, terms = {}, [], []
    for i, group in enumerate(obj["groups"]):
        fields(group, "d n C alpha", f"group {i}")
        d = integer(group["d"], f"group {i} depth", 1, G)
        n = integer(group["n"], f"count at d={d}", 1, cap)
        c = group["C"]
        require(type(c) is list and len(c) == d and all(type(x) is int for x in c)
                and any(c), f"expected {d} signed integers of nonzero norm at d={d}")
        lam = rational(group["alpha"], f"alpha at d={d}")
        require(lam <= 1, f"alpha outside [0,1] at d={d}")
        s = Q(sum(map(abs, c)), UNIT)
        if d in vectors:
            vectors[d] = [a+b for a, b in zip(vectors[d], c, strict=True)]
        else:
            vectors[d] = c
        terms.append(((1-lam)*s, (lam*s)**2/n))
        schedule.append((d, n))
    used, labels = sum(d*n for d, n in schedule), sum(n for d, n in schedule)
    require(used <= G, f"schedule uses {used} scores, budget is {G}")
    require(labels <= cap, f"schedule uses {labels} labels, cap is {cap}")
    R = rational(obj["residual"], "residual")
    level = check_residual(*elevate(vectors), R)
    upper = maximize(R, terms)/4
    require(upper == rational(obj["upper_sq"], "upper_sq"),
            "upper_sq disagrees with the exact quadratic maximum")
    return upper, tuple(sorted(schedule)), level


@dataclass(frozen=True)
class Report:
    cap: int
    schedule: tuple
    lower_sq: Q
    upper_sq: Q
    limit: int
    moments: int
    subdivisions: int

    @property
    def used(self):
        return sum(d*n for d, n in self.schedule)

    @property
    def labels(self):
        return sum(n for d, n in self.schedule)


def verify(obj):
    fields(obj, "G L K GRID UNIT designs", "certificate")
    for name, expected in (("G", G), ("L", L), ("K", K), ("GRID", GRID), ("UNIT", UNIT)):
        integer(obj[name], name, expected, expected)
    designs = obj["designs"]
    require(type(designs) is list and len(designs) == len(CAPS),
            f"expected one record per label cap {CAPS}")
    reports = {}
    for row in designs:
        fields(row, "cap primal dual", "design")
        cap = row["cap"]
        require(type(cap) is int and cap in CAPS and cap not in reports,
                f"unknown or duplicate label cap {cap!r}")
        try:
            low, count = dual(row["dual"], cap)
            high, schedule, level = primal(row["primal"], cap)
            require(0 < low <= high, "inconsistent squared-risk bounds")
        except ValueError as exc:
            raise ValueError(f"cap {cap}: {exc}") from exc
        reports[cap] = Report(cap, schedule, low, high, row["dual"]["limit"], count, level)
    return reports


def check_csv(path, reports):
    """Check counts exactly and rounded floating summaries within 1e-15 relative.

    For values below one use 1e-15 absolute. CSV entries never enter a proof.
    """
    seen = set()
    with open(path, newline="", encoding="utf-8") as src:
        rows = csv.DictReader(src, strict=True)
        require(rows.fieldnames == CSV_FIELDS, "unexpected CSV header")
        for row in rows:
            require(None not in row and None not in row.values(), "malformed CSV row")
            cap = int(row["cap"])
            require(cap in reports and cap not in seen, "unknown or duplicate CSV cap")
            seen.add(cap)
            r = reports[cap]
            for key, value in (("cap", cap), ("used", r.used), ("labels", r.labels),
                               ("groups", len(r.schedule))):
                require(row[key] == str(value), f"CSV cap {cap}: wrong {key}")
            for key, squared in (("lower", 10000*r.lower_sq), ("upper", 10000*r.upper_sq),
                                 ("factor", r.upper_sq/r.lower_sq)):
                s = row[key]
                require(len(s) <= 100 and re.fullmatch(
                        r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,3})?", s),
                        f"CSV cap {cap}: invalid {key}")
                y = Q(s)
                tol = max(Q(1), y)/10**15
                require(max(Q(0), y-tol)**2 <= squared <= (y+tol)**2,
                        f"CSV cap {cap}: {key} differs from verified result")
    require(seen == set(reports), "missing CSV design")


def display(square, up=False):
    """Return 100*sqrt(square) rounded outwards to 12 decimal places."""
    unit = 10**12
    a, b = square.numerator*(100*unit)**2, square.denominator
    q = isqrt(a//b)
    q += int(up and q*q*b != a)
    return f"{q//unit}.{q%unit:012d}"


def report(r):
    print(f"Cap {r.cap}: {r.used}/{G} scores, {r.labels} labels, {len(r.schedule)} groups")
    print("  Schedule (depth x count): " + ", ".join(f"{d}x{n}" for d, n in r.schedule))
    print(f"  Checked {r.moments} rank moments for d<{r.limit}, "
          f"supremum bound for d>={r.limit}, residual subdivision level {r.subdivisions}")
    print(f"  Minimax affine RMSE [{display(r.lower_sq)}, {display(r.upper_sq, True)}] pp")


def self_test():
    runs = [[GRID//2, -UNIT//4], [GRID, UNIT//4]]
    p, den, _ = endpoint_powers(runs, K)
    moments = {(d, j): Q(x, den) for d, j, x in beta_moments(p, 4)}
    require(moments == {(1, 1): 0, (2, 1): Q(-1, 8), (2, 2): Q(1, 8),
                        (3, 1): Q(-3, 16), (3, 2): 0, (3, 3): Q(3, 16)},
            "beta CDF test")
    target = Q(255, 131072)
    proof = dict(limit=12, runs=runs, price="0", offset="1/15",
                 target=str(target), lower_sq=str(target**2/84))
    require(dual(proof, 300) == (target**2/84, 66), "offset test")
    groups = [dict(d=d, n=1, C=[0]*(d-1)+[c], alpha="1") for d, c in ((8, -UNIT), (16, UNIT))]
    plan = dict(groups=groups, residual="0", upper_sq="1/2")
    require(primal(plan, 300) == (Q(1, 2), ((8, 1), (16, 1)), 0), "zero residual test")
    # Sum_j b_{120,j}=120. These groups cancel after 119 elevation steps.
    extra = [dict(d=1, n=1, C=[120], alpha="1"),
             dict(d=120, n=1, C=[-1]*120, alpha="1")]
    risk = (1+Q(120, UNIT)**2)/2
    wide = dict(plan, groups=groups+extra, upper_sq=str(risk))
    require(primal(wide, 300)[0] == risk, "depth-120 elevation test")
    cancelling = [dict(d=1, n=1, C=[c], alpha="1") for c in (UNIT, -UNIT)]
    repeated = dict(plan, groups=groups+59*cancelling, upper_sq="30")
    require(len(primal(repeated, 300)[1]) == 120, "120 independent groups test")
    require(check_residual([-1, 1], 1, Q(1)) == 1, "dyadic subdivision test")
    require(check_residual([-1, 2], 1, Q(7, 4)) == 2, "retained mass test")
    q = Q(1, 4)
    require(maximize(q, [(q, q*q), (q, q)]) == Q(7, 12), "interior maximum test")
    require(maximize(q, [(q, Q(0)), (Q(0), q)]) == Q(1, 2), "endpoint test")
    for fun, args in ((dual, (dict(proof, offset="0"), 300)),
                      (dual, (dict(proof, limit=2, offset="1/16"), 300)),
                      (dual, (dict(proof, target="1/2"), 300)),
                      (dual, (dict(proof, lower_sq="1/2"), 300)),
                      (primal, (dict(plan, upper_sq="1/4"), 300)),
                      (primal, (plan, 1)),
                      (check_residual, ([-1, 1], 1, Q(1, 2)))):
        try:
            fun(*args)
        except ValueError:
            continue
        raise ValueError(f"accepted invalid input to {fun.__name__}")
    print("PASS: synthetic arithmetic and rejection checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("certificate", nargs="?")
    parser.add_argument("--csv", metavar="FILE", help="also check the rounded summary CSV")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test == bool(args.certificate) or (args.self_test and args.csv):
        parser.error("provide a certificate [--csv FILE] or --self-test")
    try:
        if args.self_test:
            self_test()
        else:
            reports = verify(read_json(args.certificate))
            if args.csv:
                check_csv(args.csv, reports)
            for cap in CAPS:
                report(reports[cap])
            print("PASS: exact mixed-depth bounds" + (" and CSV checks" if args.csv else ""))
    except (OSError, ValueError, ArithmeticError, RecursionError, csv.Error) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
