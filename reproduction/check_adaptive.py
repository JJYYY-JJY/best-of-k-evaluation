"""Bound every deterministic common depth, including adaptive rank policies.

Usage (Python 3.11+ standard library)
    python3 -B check_adaptive.py affine_certificates.json skip_certificate.json
    python3 -B check_adaptive.py --self-test

The parameter t takes values j/2, j=-2,-1,0,1,2, with probabilities
(2,3,4,3,2)/14. For a feasible h with half contrast m and rank envelope
e, iid signs with mean e*t simulate any rank policy on (1+t*h)/2.
This program encloses the Bayes risk in that easier experiment. All bounds
are in accuracy units squared. Only the printout uses percentage points.
Use the bounded-coin lemma for depths through 18, the five-point prior
for 19 through 47, and an exact beta-binomial prior calculation thereafter.
The second certificate supplies extra step witnesses for depths 24 to 30.
Its older constant-slate envelope is unused. For the mixed-depth omission
upper bound run check_omission.py separately.
"""
import argparse
from fractions import Fraction as Q
from math import comb
import sys

import check_affine as affine
import check_depths as base
import check_mixture

WEIGHTS = (2, 3, 4, 3, 2)
GRID = tuple(range(-2, 3))
UNIT = 2**96
EXTRA = range(24, 31)
PROFILE_FIELDS = set("d n E eps_denom runs scale lower risk".split())
COMMON_FLOOR = Q("0.0206582")
OMISSION_CEILING = Q("0.0205434")
require = base.require


def posterior_bound(n, e):
    """Floor each positive variance contribution at resolution 2**(-96)."""
    require(type(n) is int and n > 0 and 0 <= e <= 1, "bad sign experiment")
    E, D = e.numerator, e.denominator
    # Sign probability at j/2 is (2D+jE)/(4D).
    terms = [(2*D+j*E, 2*D-j*E, w) for j, w in zip(GRID, WEIGHTS, strict=True)]
    denom = sum(WEIGHTS)*(4*D)**n
    lo = mass = 0
    for k in range(n+1):
        r = [w*a**k*b**(n-k) for a, b, w in terms]
        count = comb(n, k)
        a = sum(r)
        # Posterior variance via the weighted disagreement of two draws.
        # The grid spacing is 1/2. The factor 1/4 goes in the denominator.
        pairs = sum(r[i]*r[j]*(i-j)**2 for i in range(len(r)) for j in range(i))
        require(a > 0 and pairs >= 0, "invalid posterior")
        mass += count*a
        lo += (UNIT*count*pairs)//(4*a*denom)
    require(mass == denom, "incomplete count law")
    return Q(lo, UNIT), Q(lo+n+1, UNIT)


def deep_bound():
    """At most 100 queries. Direct signs of mean t simulate all rank policies.

    On (1+t*sign(g))/2 the contrast is t/4. Under p=(1+t)/2 ~ Beta(5,5)
    use the beta-binomial count law and posterior variance of t=2p-1.
    This experiment can discard signs to simulate smaller sample sizes.
    """
    n = affine.G//affine.STOP
    require(n == 100 and affine.K == 2*affine.L, "unexpected deep regime")
    total = comb(n+9, 9)
    mass = loss = 0
    for k in range(n+1):
        w = comb(k+4, 4)*comb(n-k+4, 4)
        mass += w
        loss += w*4*(k+5)*(n-k+5)
    require(mass == total, "incomplete beta-binomial count law")
    return Q(loss, 16*total*(n+10)**2*(n+11))


def step_bound(row, d):
    """Check the full rank envelope and the half contrast, then integrate."""
    n = affine.G//d
    base.integer_fields(row, d=d, n=n, eps_denom=affine.EPS)
    require(n <= affine.CAP and type(row["E"]) is int and 0 < row["E"] < affine.EPS,
            "invalid sign experiment")
    e = Q(row["E"], affine.EPS)
    m, _ = base.dual(row, e)
    lo, hi = posterior_bound(n, e)
    return m*m*lo, m*m*hi


def extra_bounds(skip):
    require(type(skip) is dict and set(skip) == {"profiles", "envelope"},
            "unexpected skip certificate fields")
    rows = skip["profiles"]
    require(type(rows) is list and len(rows) == len(EXTRA), "expected seven step profiles")
    result = {}
    for row in rows:
        require(type(row) is dict and set(row) == PROFILE_FIELDS, "bad step profile fields")
        d = row["d"]
        require(type(d) is int and d in EXTRA and d not in result,
                "expected each depth 24 through 30 exactly once")
        try:
            result[d] = step_bound(row, d)
            require(result[d][0] == base.rational(row["risk"]), "different squared Bayes bound")
        except ValueError as exc:
            raise ValueError(f"extra step witness d={d}: {exc}") from exc
    require(set(result) == set(EXTRA), "incomplete extra step witnesses")
    return result


def self_test():
    for n in (1, 2, 3, 6):
        for e in (Q(0), Q(3, 11), Q(1, 2), Q(1)):
            # Independent direct posterior second moment minus squared mean.
            brute = Q(0)
            for k in range(n+1):
                rows = []
                for j, w in zip(GRID, WEIGHTS):
                    p = (1+Q(j, 2)*e)/2
                    rows.append(Q(w, sum(WEIGHTS))*comb(n, k)*p**k*(1-p)**(n-k))
                first = sum(x*Q(j, 2) for x, j in zip(rows, GRID))
                second = sum(x*Q(j*j, 4) for x, j in zip(rows, GRID))
                brute += second-first**2/sum(rows)
            lo, hi = posterior_bound(n, e)
            require(lo <= brute < hi, "Bayes enclosure")
    require(deep_bound() == Q(1, 1936), "deep beta-binomial bound")
    print("PASS posterior arithmetic and deep beta-binomial bound")


def verify(doc, skip, verbose=False):
    # Start with independently verified step functions, not rounded RMSEs.
    bounds = affine.verify_designs(doc)
    require((affine.G, affine.CAP, affine.STOP) == (4800, 300, 48), "different budgets")
    lookup = {(r["tag"], r["d"]): r for r in doc["designs"]}
    extra = extra_bounds(skip)
    base.check_simulation(8)
    # The scalar comparison gives more than 0.802176 times each affine lower bound.
    # See check_factor.py for the constant and the paper for the reduction.
    # Depths below 8 can be simulated at depth 8 with 4800 slates.
    # The uncapped lower bounds remain valid when fewer labels are allowed.
    shallow = min([bounds[affine.SHALLOW][0]] +
                  [bounds["depth", d][0] for d in range(8, 19)])*Q('0.802176')
    require(shallow >= Q('0.0227021')**2, "shallow-depth RMSE lower bound")
    deep = deep_bound()
    require(deep == affine.deep_lower(), "deep common lower bound")
    risks = {}
    for d in range(19, 48):
        row = lookup["depth", d]
        original = step_bound(row, d)
        risks[d] = max(original[0], extra[d][0]) if d in extra else original[0]
        if verbose:
            print("d", d, "n", row["n"], "Bayes RMSE", affine.interval(original),
                  "extra " + affine.interval(extra[d]) if d in extra else "")
    d = min(risks, key=risks.get)
    common = min(shallow, risks[d], deep)
    check_mixture.design()
    two = check_mixture.risk()[2]**2
    upper, witness = min((bounds["depth", i][1], i) for i in risks)
    allowed = [i for i, x in risks.items() if x <= upper]
    require(allowed and min(shallow, deep) > upper and risks[witness] <= upper,
            "inconsistent common-depth candidate set")
    require(common >= COMMON_FLOOR**2 > max(two, OMISSION_CEILING**2),
            "strict common-depth floor or separation failed")
    print("Verified all seven additional step profiles at depths 24-30")
    print("Common depths 1-18 >=", affine.display(shallow), "pp")
    print("Common depths 19-47 >=", affine.display(risks[d]), "pp, weakest bound at d", d)
    print("Common depths 48-4800 >=", affine.display(deep), "pp")
    print("Adaptive rank-only common-depth minimax RMSE", affine.interval((common, upper)),
          "using upper witness d", witness)
    print("Possible optimal fixed depths", affine.ranges(allowed))
    print("Two-depth RMSE <=", affine.display(two, True), "pp")
    print("Common-depth floor >= 0.0206582, above the separate omission target 0.0205434")
    print("PASS strict separation for every fixed depth, with or without a 300-label cap")
    return common, upper, allowed


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("affine_certificate", nargs="?")
    p.add_argument("skip_certificate", nargs="?")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if (args.self_test and (args.affine_certificate or args.skip_certificate)) or (
            not args.self_test and not (args.affine_certificate and args.skip_certificate)):
        p.error("provide affine_certificates.json skip_certificate.json or --self-test")
    try:
        if args.self_test:
            self_test()
        else:
            verify(base.read_json(args.affine_certificate),
                   base.read_json(args.skip_certificate), args.verbose)
    except (OSError, ValueError, ArithmeticError, TypeError, KeyError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
