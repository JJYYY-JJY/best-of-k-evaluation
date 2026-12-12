#!/usr/bin/env python3
"""Verify three one-label vote certificates with standard-library arithmetic.

    python3 check_votes.py --input certified_votes.json
    python3 check_votes.py --primary primary_rule.json
    python3 check_votes.py --self-test

The full input is a JSON object keyed by signed, invariant, ordered. The
primary-only mode checks the signed record in isolation. Both modes use
the corrected lower and gap fields and prove bounds for
the actual 5% error target. Reported decimals are redundant cross-checks,
never proof inputs. All ranks are low to high. Python 3.9+.
"""
import argparse
from decimal import Decimal
from fractions import Fraction as Q
import json
from math import comb
import sys

M, L, K, N = 8, 8, 16, 500
GRID, UNIT, EPS = 2**30, 10**11, 10**8
PRIMARY = [-66549585, 358290611, 0, -2729895974, 0, 29576411691,
           -91243565925, 58690040066]
TABLE = {"signed": "13.344", "invariant": "13.605", "ordered": "16.561"}
BASE = set("m L K n E C runs denom lower upper gap bias".split())
MAX_BYTES = 2**20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "duplicate JSON field")
        out[key] = value
    return out


def number(token):
    require(len(token) <= 80, "overlong numeric literal")
    x = Decimal(token)
    require(x.is_finite() and abs(x.as_tuple().exponent) <= 100,
            "nonfinite or out-of-range decimal")
    return Q(x)


def load(path):
    with open(path, "rb") as f:
        data = f.read(MAX_BYTES + 1)
    require(len(data) <= MAX_BYTES, "certificate exceeds 1 MiB")
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique,
                      parse_float=number, parse_constant=number)


def validate(name, rec):
    extra = {"grid", "eps_denom", "amp", "scale", "width"} if name == "signed" else {"upward"}
    require(type(rec) is dict and set(rec) == BASE | extra, "unexpected or missing fields")
    fixed = dict(m=M, L=L, K=K, n=N, denom=UNIT)
    if name == "signed":
        fixed.update(grid=GRID, eps_denom=EPS)
    else:
        require(rec["upward"] is (name == "ordered"), "incorrect cone flag")
    for k, v in fixed.items():
        require(type(rec[k]) is int and rec[k] == v, "bad " + k)
    require(type(rec["E"]) is int and 0 < rec["E"] < EPS, "invalid bias numerator")
    c = rec["C"]
    require(type(c) is list and len(c) == M and
            all(type(x) is int and abs(x) <= 100 * UNIT for x in c) and any(c),
            "invalid coefficient vector")
    if name == "signed":
        require(c == PRIMARY, "different published unrestricted coefficients")
    else:
        require(sum(c) == 0, "coefficients must sum to zero")
        if name == "ordered":
            require(all(sum(c[:j]) <= 0 for j in range(1, M)), "positive prefix")
    runs = rec["runs"]
    require(type(runs) is list and 1 <= len(runs) <= 4096, "bad run count")
    left = 0
    for run in runs:
        require(type(run) is list and len(run) == 2 and
                all(type(x) is int for x in run), "expected integer endpoint and height")
        right, height = run
        require(left < right <= GRID and abs(height) <= UNIT, "invalid step function")
        left = right
    require(left == GRID, "step function does not cover [0,1]")


def error(n, e):
    """Bin(n,(1+e)/2) lower tail, with half weight on an exact tie."""
    a, b = e.denominator + e.numerator, e.denominator - e.numerator
    twice = sum((1 if 2*j == n else 2) * comb(n, j) * a**j * b**(n-j)
                for j in range(n//2 + 1))
    return Q(twice, 2 * (a+b)**n)


# Ordinary power coefficients in increasing degree. Rank index j starts at 0.
def density(m, j):
    return [0]*j + [m * comb(m-1, j) * comb(m-1-j, i) * (-1)**i
                    for i in range(m-j)]


BETA = [density(M, j) for j in range(M)]
G = [K * (i == K-1) - L * (i == L-1) for i in range(K)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def constraints(name, z):
    """Each returned linear form must be <= e, including both signs if needed."""
    if name == "signed":
        return [s*x for x in z for s in (1, -1)]
    return [(y-x)/2 for i, x in enumerate(z) for j, y in enumerate(z)
            if i < j or (name == "invariant" and i > j)]


def dual(name, runs, lo, hi):
    # Compute integral h(u) u**i du directly over each constant run.
    totals = [0]*K
    left = 0
    for right, height in runs:
        for i in range(K):
            totals[i] += height * (right**(i+1) - left**(i+1))
        left = right
    powers = [Q(x, UNIT * (i+1) * GRID**(i+1)) for i, x in enumerate(totals)]
    z = [dot(b, powers) for b in BETA]
    forms = constraints(name, z)
    peak = max(forms)
    scale = hi/peak if peak > hi else Q(1)
    value = dot(G, powers)
    require(value > 0, "nonpositive dual value")
    for endpoint in (lo, hi):
        factor = scale * endpoint / hi
        require(0 < factor <= 1 and all(abs(h)*factor <= UNIT for _, h in runs),
                "invalid scaled dual heights")
        require(all(x <= endpoint for x in constraints(name, [factor*t for t in z])),
                "dual constraint violated")
    return value*scale/2, scale, peak, len(forms)


def abs_integral(p, depth=18):
    """Enclose integral |P| by exact rational bounds, P in integer powers.

    Split via P(t/2), P((1+t)/2) in power coordinates, clearing 2**degree.
    On a leaf use t**i = sum_{j>=i} C(j,i)/C(d,i) B_{d,j}(t).
    Each nonnegative Bernstein basis function integrates to 1/(d+1).
    A dominant constant term guarantees all Bernstein coefficients have
    the same sign, so that interval can be integrated directly.
    """
    d = len(p)-1
    if abs(p[0]) >= sum(abs(x) for x in p[1:]):
        a = abs(sum(Q(x, i+1) for i, x in enumerate(p)))
        return a, a
    if depth == 0:
        z = [sum(Q(p[i]*comb(j, i), comb(d, i)) for i in range(j+1))
             for j in range(d+1)]
        return abs(sum(z))/(d+1), sum(map(abs, z))/(d+1)
    a = [x << (d-i) for i, x in enumerate(p)]
    b = [sum(a[i]*comb(i, j) for i in range(j, d+1)) for j in range(d+1)]
    l1, u1 = abs_integral(a, depth-1)
    l2, u2 = abs_integral(b, depth-1)
    return (l1+l2)/2**(d+1), (u1+u2)/2**(d+1)


def reported(rec, field, value):
    x = rec[field]
    require(type(x) in (int, Q) and x >= 0 and abs(x-value) <= Q(1, 10**15),
            "inconsistent reported " + field)


def rounding(lo, hi, target):
    radius = Q(1, 2*10**len(target.split(".")[1]))
    require(Q(target)-radius < lo <= hi < Q(target)+radius,
            "interval does not certify rounding to " + target)


def verify(name, rec, lo, hi):
    c = rec["C"]
    lower_hi, scale, peak, count = dual(name, rec["runs"], lo, hi)
    lower = lower_hi * lo/hi
    residual = [UNIT*x for x in G]
    for weight, row in zip(c, BETA):
        for j, x in enumerate(row):
            residual[j] -= weight*x
    a, b = abs_integral(residual)
    amp = Q(sum(map(abs, c)), UNIT)
    bias, penalty = b/(2*UNIT), hi*amp/2
    upper = bias + penalty
    # The zero-vector margin is max(u**8-u**16) = 1/4.
    require(0 <= a <= b and 0 < lower <= lower_hi <= upper < Q(1, 4),
            "inconsistent primal and dual bounds")
    rounding(100*lower, 100*upper, TABLE[name])
    if name == "signed":
        require(Q("13.34351") < 100*lower and 100*upper < Q("13.34352"),
                "failed the finer unrestricted margin")
        rounding(amp, amp, "1.82665")
        require(bias <= Q("0.06631"), "unrestricted residual bound exceeded")
        reported(rec, "amp", amp)
        reported(rec, "scale", scale)
        width = Q(4*(M+1)*sum(comb(2*K, K-j) for j in range(M+1, K+1, 2*(M+1))), 4**K)
        reported(rec, "width", width)
    for key, val in (("lower", lower), ("upper", upper),
                     ("gap", upper-lower), ("bias", bias)):
        reported(rec, key, val)
    return dict(dual_lower=lower, primal_upper=upper, residual_half_upper=bias,
                penalty_half=penalty, norm=amp, raw_dual_peak=peak,
                shrink_at_upper=scale, constraints=count)


def decimal(x, up=False, places=13):
    # Outward rounding for display only.
    unit = 10**places
    k = -((-x.numerator * unit)//x.denominator) if up else x.numerator * unit//x.denominator
    return f"{'-' if k < 0 else ''}{abs(k)//unit}.{abs(k)%unit:0{places}d}"


def check(obj, primary, exact):
    records = {"signed": obj} if primary else obj
    require(type(records) is dict and (primary or set(records) == set(TABLE)),
            "expected exactly signed, invariant and ordered certificates")
    for name in records:
        validate(name, records[name])
    E = records["signed"]["E"]
    require(E == 7349732 and all(r["E"] == E for r in records.values()),
            "different bias bracket")
    lo, hi = Q(E-1, EPS), Q(E, EPS)
    left, right = error(N, lo), error(N, hi)
    require(left > Q(1, 20) >= right, "coin tails do not bracket 5%")
    results = {}
    for name, rec in records.items():
        try:
            results[name] = verify(name, rec, lo, hi)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    print(f"m=L={M}, K={K}, n={N}, fair majority ties")
    print(f"error({decimal(lo, places=8)}) >= {decimal(left)} > 0.05")
    print(f"error({decimal(hi, places=8)}) <= {decimal(right, True)} <= 0.05")
    for name, r in results.items():
        a, b = r["dual_lower"], r["primal_upper"]
        print(f"{name}: [{decimal(100*a)}, {decimal(100*b, True)}] percentage points"
              f" -> {TABLE[name]}  ({r['constraints']} dual inequalities per endpoint)")
        print(f"  S = {decimal(r['norm'], places=11)},"
              f" R/2 <= {decimal(r['residual_half_upper'], True)},"
              f" e_plus*S/2 <= {decimal(r['penalty_half'], True)},"
              f" dual scale >= {decimal(r['shrink_at_upper'])}")
        if exact:
            for key, x in r.items():
                print(f"  {key} = {x}")
    print("PASS (single primary rule only)" if primary else "PASS (all three vote certificates)")


def self_test():
    require(error(2, Q(1, 2)) == Q(1, 4) and error(4, Q(1, 2)) == Q(5, 32),
            "fair tie sum")
    require(abs_integral([-1, 2], 1) == (Q(1, 2), Q(1, 2)), "midpoint root")
    require(abs_integral([1, -4, 4], 1) == (Q(1, 3), Q(1, 3)), "double root")
    require(all(dot(b, [Q(1, j+1) for j in range(M)]) == 1 for b in BETA),
            "rank densities")
    z = [Q(1), Q(-1), Q(0)]
    require(max(constraints("ordered", z)) == Q(1, 2) and
            max(constraints("invariant", z)) == 1, "orientation")
    require(dual("signed", [[GRID//2, -UNIT], [GRID, UNIT]], Q(1, 4), Q(1, 2))[1] < 1,
            "dual contraction")
    # Exercise the difference between the cones without a fitted certificate.
    toy = dict(m=M, L=L, K=K, n=N, denom=UNIT, E=1, C=[-1, 1]+[0]*(M-2),
               runs=[[GRID, 0]], upward=True, lower=0, upper=0, gap=0, bias=0)
    validate("ordered", toy)
    reverse = [1, -1]+[0]*(M-2)
    validate("invariant", dict(toy, upward=False, C=reverse))
    for cls, edits in (("ordered", dict(C=reverse)),
                       ("invariant", dict(upward=False, C=[1]*M)),
                       ("ordered", dict(E=True)),
                       ("ordered", dict(runs=[[GRID-1, 0]])),
                       ("ordered", dict(runs=[[GRID, UNIT+1]]))):
        try:
            validate(cls, dict(toy, **edits))
        except ValueError:
            continue
        raise ValueError("malformed witness passed validation")
    print("PASS (synthetic checks only)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", metavar="FILE", help="full three-record certificate")
    group.add_argument("--primary", metavar="FILE", help="single unrestricted record")
    group.add_argument("--self-test", action="store_true", help="small synthetic checks")
    parser.add_argument("--exact", action="store_true", help="also print exact objective fractions")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
        else:
            check(load(args.input or args.primary), args.primary is not None, args.exact)
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
