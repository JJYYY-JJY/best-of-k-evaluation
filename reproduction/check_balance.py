#!/usr/bin/env python3
"""Verify the balanced mixed-depth certificate with Python 3.11+ stdlib.

    python check_balance.py balanced.json
    python check_balance.py --self-test

Keep check_price.py alongside this file. The target is A_16 - A_8.
Conditional on an exogenous schedule, each independent slate supplies a
signed rank vote drawn independently with equal positive and negative mass.
The estimator is affine in those votes with weights fixed by the schedule.
The price lower bound concerns this class, including randomized schedules.
Aggregate cancellation across slates alone does not justify it.

Within an observed tie block, sum its coefficients and query a uniform
member of a block sampled proportionally to the absolute block sum. Use
the reduced norm for that slate, returning zero if the norm is zero.
Exchangeability preserves the conditional mean and the triangle inequality
reduces the second moment. On continuous scores this agrees with the
unmerged rule, so the same lower bound applies to this tie-aware extension.
"""
import argparse
from fractions import Fraction as Q
import sys

sys.dont_write_bytecode = True
import check_price as price
from check_price import G, GRID, K, L, UNIT, fields, integer, rational, require


CAP = 300


def covered(x, den, cost):
    """Check (x/den)^2 / (1-(x/den)^2) <= cost by cross multiplication."""
    return 0 <= x < den and x*x*cost.denominator <= (den*den-x*x)*cost.numerator


def dual(obj):
    fields(obj, "limit runs price offset target lower_sq", "dual")
    limit = integer(obj["limit"], "limit", 1, G+1)
    rate = rational(obj["price"], "price")
    offset = rational(obj["offset"], "offset")
    powers, den, peak = price.endpoint_powers(obj["runs"], max(K, limit-1))
    target = Q(powers[K]-powers[L], den)
    require(target > 0 and target == rational(obj["target"], "target"),
            "dual target must equal the integral of h against a_16 - a_8")

    # For a balanced vote, its mean on the dual profile is half a
    # difference of convex combinations of rank moments. The extreme
    # pair attains the bound. Ranks are enumerated high to low.
    low, high, totals, seen = ([0]*limit for _ in range(4))
    for d, j, x in price.beta_moments(powers, limit):
        require(j == d-seen[d] and j >= 1, f"unexpected rank at depth {d}")
        if not seen[d]:
            low[d] = high[d] = x
        low[d] = min(low[d], x)
        high[d] = max(high[d], x)
        totals[d] += x
        seen[d] += 1
    first_raw_failure = None
    for d in range(1, limit):
        require(seen[d] == d and totals[d] == d*powers[1],
                f"incomplete or inconsistent rank moments at depth {d}")
        cost = d*rate+offset
        require(covered(high[d]-low[d], 2*den, cost),
                f"insufficient half-range price at depth {d}")
        if first_raw_failure is None and not covered(max(abs(low[d]), abs(high[d])), den, cost):
            first_raw_failure = d

    # Every rank density integrates to one, so even an unrestricted
    # moment is at most ||h||_infinity. The price is nondecreasing.
    require(covered(peak, UNIT, limit*rate+offset),
            f"insufficient supremum price for depths >= {limit}")
    lower = target**2 / (4*(1+G*rate+CAP*offset))
    require(lower == rational(obj["lower_sq"], "lower_sq"),
            "lower_sq does not match target and budget charges")
    return lower, sum(seen), first_raw_failure


def primal(obj):
    # This checks vector dimensions and types, both hard caps, degree
    # elevation, the L1 residual, and the exact maximum of the risk bound.
    result = price.primal(obj, CAP)
    for i, group in enumerate(obj["groups"]):
        require(sum(group["C"]) == 0, f"unbalanced coefficients in group {i}")
    return result


def verify(obj):
    fields(obj, "G B L K GRID UNIT primal dual", "certificate")
    for key, fixed in dict(G=G, B=CAP, L=L, K=K, GRID=GRID, UNIT=UNIT).items():
        integer(obj[key], key, fixed, fixed)
    lower, count, raw_failure = dual(obj["dual"])
    upper, schedule, level = primal(obj["primal"])
    require(0 < lower <= upper, "inconsistent risk interval")
    report = price.Report(CAP, schedule, lower, upper, obj["dual"]["limit"], count, level)
    return report, raw_failure


def show(obj):
    r, raw_failure = verify(obj)
    d = obj["dual"]
    print(f"Balanced signed votes, A_{K} - A_{L}, {r.used}/{G} scores, "
          f"at most {r.labels}/{CAP} labels")
    print("Depth x count =", ", ".join(f"{depth}x{n}" for depth, n in r.schedule))
    print(f"Residual subdivision level {r.subdivisions}")
    print(f"Price at depth d = d * ({d['price']}) + ({d['offset']})")
    print(f"Checked {r.moments} rank moments for d < {r.limit} by half-range "
          f"and all d >= {r.limit} by the supremum bound")
    if raw_failure is not None:
        print(f"The unrestricted absolute-moment constraint first fails at d={raw_failure}")
    else:
        print("The same prices also cover unrestricted absolute rank moments")
    print(f"Balanced affine minimax RMSE in [{price.display(r.lower_sq)}, "
          f"{price.display(r.upper_sq, True)}] percentage points")
    print("Upper/lower RMSE ratio <=", price.display(r.upper_sq/(10000*r.lower_sq), True))
    print("PASS for independent balanced votes, including merging within score ties")


def self_test():
    # Adding a constant to h preserves the target and every half-range.
    # Here the two depth-2 moments are -1/8 and 3/8 around 1/8.
    runs = [[GRID//2, -3*UNIT//8], [GRID, 5*UNIT//8]]
    target = Q(255, 65536)
    rate = Q(25, 117)  # Supremum 5/8 charged at depth 3.
    lower = target**2/(4*(1+G*rate))
    proof = dict(runs=runs, limit=3, price=str(rate), offset="0",
                 target=str(target), lower_sq=str(lower))
    require(dual(proof) == (lower, 3, None), "shifted dual")
    # A constant shift large enough to break the uncentered depth-1 price.
    runs2 = [[GRID//2, UNIT//4], [GRID, 3*UNIT//4]]
    target2 = target/2
    shifted = dict(runs=runs2, limit=16, price="1/10", offset="0",
                   target=str(target2), lower_sq=str(target2**2/(4*(1+G//10))))
    require(dual(shifted) == (target2**2/(4*(1+G//10)), 120, 1), "half-range test")
    raw = dict(groups=[dict(d=d, n=1, C=[0]*(d-1)+[x], alpha="1")
                       for d, x in ((L, -UNIT), (K, UNIT))], residual="0", upper_sq="1/2")
    require(price.primal(raw, CAP)[0] == Q(1, 2), "raw test setup")
    for func, arg, cause in (
        (primal, raw, "unbalanced"),
        (dual, dict(proof, price="0"), "half-range"),
        (dual, dict(proof, price="1/10"), "supremum"),
        (dual, dict(proof, lower_sq="0"), "lower_sq"),
    ):
        try:
            func(arg)
        except ValueError as exc:
            require(cause in str(exc), f"wrong rejection reason for {cause}")
        else:
            raise ValueError(f"accepted invalid certificate for {cause}")
    print("PASS for synthetic arithmetic and rejection checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("certificate", nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test == bool(args.certificate):
        parser.error("provide a certificate or --self-test")
    try:
        if args.self_test:
            self_test()
        else:
            show(price.read_json(args.certificate))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
