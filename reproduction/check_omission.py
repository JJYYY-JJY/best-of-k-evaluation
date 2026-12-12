#!/usr/bin/env python3
"""Verify the top-omission policy for Delta = A16 - A8. Python 3.11+ stdlib.

    python3 -B check_omission.py top_certificate.json
    python3 -B check_omission.py --self-test

Use 104 independent depth-15 slates and 135 depth-24 slates. Transfer a
negative weight from depth 24 to ranks 11 and 13 at depth 15, omitting
every transferred rank tied with the maximum. Compensate at depth 24
by averaging the retained transfer over uniform depth-15 subsets.

Within a slate sum coefficients by score block, then query one rank
proportionally to absolute block mass, uniformly within the selected block.
Return sign times total absolute mass times (Y-1/2), or zero if no mass.
Add the two sample means and multiply by sqrt(N)/(1+sqrt(N)). Scores and
labels are conditionally iid pairs given a question, with the same question
distribution throughout. See check_adaptive.py for the separate common-
depth lower bound. The JSON records the original Bernstein certificate.
The sharper six-subset envelope and a lower witness use the policy alone.
"""
import argparse
from fractions import Fraction as Q
import json
from math import comb
from pathlib import Path
import re
import sys

L, K, M, D = 8, 16, 15, 24
N1, N2 = 104, 135
N = N1+N2
R, S = Q(N1, N), Q(N2, N)
T = Q(2, 3)                  # norm of the original direct coefficient vector
A = T*R                       # amount transferred
V = {11: Q(1, 10), 13: Q(9, 10)}
TARGET = Q("0.0206411")
PROCEDURE_FLOOR = Q("0.0203924")
SHARP_CEILING = Q("0.0205434")
COMMON_FLOOR = Q("0.0206582")  # Verified separately by check_adaptive.py.
FIELDS = set("degree largest bound sigma tau peak_ninth inflation upper".split())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"duplicate field {k}")
        result[k] = v
    return result


def read_certificate(path):
    with path.open("rb") as src:
        raw = src.read(16385)
    require(len(raw) <= 16384, "oversized top certificate")
    doc = json.loads(raw, object_pairs_hook=unique)
    require(type(doc) is dict and set(doc) == FIELDS, "unexpected certificate fields")
    require(type(doc["degree"]) is int and M <= doc["degree"] <= 512,
            "invalid Bernstein degree")
    for k in FIELDS - {"degree"}:
        text = doc[k]
        require(type(text) is str and len(text) <= 2048 and
                re.fullmatch(r"[0-9]+(?:/[1-9][0-9]*)?", text),
                f"{k} must be a quoted nonnegative rational")
        doc[k] = Q(text)
    return doc


def elevate(weights, degree):
    """Raise ordinary Bernstein coefficients one degree at a time."""
    w = list(weights)
    for n in range(len(w), degree+1):
        w = [w[0]] + [(i*w[i-1]+(n-i)*w[i])/n for i in range(1, n)] + [w[-1]]
    return w


def omitted(z):
    """Fraction H of v in the top block of a short slate with z maxima."""
    return sum((w for i, w in V.items() if i > M-z), Q(0))


def transfer():
    """Check compensation on every possible contiguous tied block.

    Use one uniform M-subset of the deep slate. Count its selected ranks
    strictly below, within and strictly above a block. The transferred
    mass in the block survives precisely when the last count is positive.
    This proves the conditional coefficient identity for every partition.
    """
    require((N, N1*M+N2*D) == (239, 4800) and N <= 300, "budget mismatch")
    require(sum(V.values()) == 1 and min(V.values()) > 0 and max(V) < M, "bad shallow law")
    # The coefficient at rank j for a uniform k-subset's maximum is
    # C(j-1,k-1)/C(D,k). The expected label difference is Delta.
    c = [Q(comb(j-1, K-1), comb(D, K))-Q(comb(j-1, L-1), comb(D, L))
         for j in range(1, D+1)]
    require(sum(c) == 0 and sum(map(abs, c)) == T and c[-1] == T/2, "direct weights")
    # Elevate the normalized rank densities via ordinary Bernstein controls.
    controls = [M*V.get(j, Q(0)) for j in range(1, M+1)]
    w = [x/D for x in elevate(controls, D-1)]
    require(sum(w) == 1 and max(c[i]+A*w[i] for i in range(D-1)) <= 0,
            "transfer changes a negative rank's sign")

    total = comb(D, M)
    tops = []
    for start in range(D):
        for end in range(start+1, D+1):
            size = end-start
            kept = removed = Q(0)
            mass = 0
            for low in range(min(start, M)+1):
                for inside in range(min(size, M-low)+1):
                    above = M-low-inside
                    ways = comb(start, low)*comb(size, inside)*comb(D-end, above)
                    if not ways:
                        continue
                    mass += ways
                    block = sum((v for j, v in V.items() if low < j <= low+inside), Q(0))
                    if above:
                        kept += ways*block
                    else:
                        require(block == omitted(inside), "top occupancy mismatch")
                        removed += ways*block
            label = f"ranks {start+1}-{end}"
            require(mass == total and (kept+removed)/total == sum(w[start:end]),
                    f"incorrect lifted mass on {label}")
            raw = sum(c[start:end])
            deep = raw + A*(sum(w[start:end])-removed/total)
            require(deep-A*kept/total == raw, f"compensation failed on {label}")
            if end < D:
                require(deep <= 0, f"positive nonmaximum block on {label}")
            else:
                require(deep == raw >= 0 and (raw > 0) == (size <= D-L),
                        f"wrong top block on {label}")
                # x = E[H * 1{short max = deep max} | deep slate].
                # y = E[H * 1{short max < deep max} | deep slate] is in [0,p].
                p = Q(comb(start, M), total)
                tops.append((raw, removed/total, p))
    return tops


def inflation_constants(tops):
    """Bound the increase in the normalized second moment.

    Normalize both masses by T. The shallow norm is R*(1-H). At
    depth D the only positive block is the maximum, of mass P before
    normalization. Total signed weight is A*(1-x-y), so the deep norm
    is 2P/T - R*(1-x-y). Since (1-H)^2 <= 1-H, the normalized second
    moment minus one is bounded conditionally by
        R*(1-x-y) + (2P/T-R*(1-x-y))^2/S - 1.
    Subtracting sigma*y-tau*x leaves a convex quadratic in y. Check
    both endpoints for every possible maximum multiplicity.
    """
    require(len(tops) == D and R+S == 1, "missing maximum blocks")
    pmax = Q(D-M, D)
    sigma = R + R**2*pmax/S
    tau = 3*R - R**2/S
    require(tau > 0, "nonpositive tail penalty")
    for P, x, p in tops:
        require(0 <= p <= pmax and 0 <= x <= 1-p, "invalid top probabilities")
        for y in (Q(0), p):
            shallow = R*(1-x-y)
            excess = shallow + (2*P/T-shallow)**2/S - 1
            require(excess <= sigma*y-tau*x, "top multiplicity envelope failed")
    return sigma, tau


def bernstein_ratio(degree):
    """Bound E H(Bin(M,t)) by a constant times 1-(1-t)^3 on [0,1]."""
    top = elevate([omitted(i) for i in range(M+1)], degree)
    diff = elevate([Q(0), Q(1), Q(1), Q(1)], degree)
    require(top[0] == diff[0] == 0 and min(diff[1:]) > 0,
            "invalid denominator at the left endpoint")
    ratio = max(a/b for a, b in zip(top[1:], diff[1:], strict=True))
    require(all(a <= ratio*b for a, b in zip(top, diff, strict=True)),
            "Bernstein dominance failed")
    return ratio


def envelope(doc, sigma, tau):
    """Reduce the expected inflation to a one-variable polynomial maximum.

    Given the short maximum at score s with CDF value F, the other D-M
    draws are below or equal with probability F^(D-M). Thus the signed
    contribution is H*[sigma-(sigma+tau)*F^(D-M)]. At an atom with
    left CDF F0 its H-mass is F^M E H(Bin(M,1-F0/F)). Nonatoms have H=0.
    The Bernstein ratio bounds this mass by bound*(F^3-F0^3)*F^(M-3).
    Discard negative contributions. The increments F^3-F0^3 sum to at
    most one, even with countably many atoms, separately for every question.
    """
    require((sigma, tau) == (doc["sigma"], doc["tau"]), "sigma or tau mismatch")
    largest = bernstein_ratio(doc["degree"])
    require(largest == doc["largest"] <= doc["bound"], "Bernstein ratio mismatch")
    # For x=F^3 maximize x^4*(sigma-(sigma+tau)*x^3) on [0,1].
    # The derivative is x^3*(4*sigma-7*(sigma+tau)*x^3).
    require((M-3, D-M) == (12, 9), "wrong CDF powers")
    ninth = 4*sigma/(7*(sigma+tau))
    require(0 < ninth < 1 and ninth == doc["peak_ninth"], "incorrect interior maximum")
    cube = ninth**4*(sigma-(sigma+tau)*ninth)**3
    require(doc["bound"]**3*cube <= doc["inflation"]**3,
            "reported inflation does not cover the cubic comparison")
    return largest


def six_subset(sigma, tau):
    """Bound inflation using six of the fifteen short positions.

    If i positions hit an atom, q[i] is the probability a uniform six-
    subset hits it. Averaging omitted(i) <= factor*q[i] over Bin(M,y)
    bounds G(y) by factor*(1-(1-y)^6). Write x and x0 for the right
    and left CDF at this atom and y=1-x0/x. The other nine draws are
    all <= the atom with probability x^9, so its excess contribution
    is bounded by x^15 G(y) (sigma-c*x^9). Nonatoms have no omission.

    Drop x >= t, where t^9=sigma/c. The remaining terms are bounded
    by factor*(x^6-x0^6)*z*(sigma-c*z), z=x^9. The disjoint intervals
    (x0,x] lie inside [0,t], so their sixth-power increments sum to at
    most t^6, also with countably many atoms and a continuous component.
    """
    require(M-6 == D-M == 9, "six-subset powers")
    q = [1-Q(comb(M-i, 6), comb(M, 6)) for i in range(M+1)]
    factor = Q(117, 106)
    require(q[3] == Q(53, 65) and omitted(3) == factor*q[3]
            and omitted(5) < factor*q[5], "six-subset critical values")
    for i, hit in enumerate(q):
        require(0 <= omitted(i) <= factor*hit, f"six-subset dominance at i={i}")
    c = sigma+tau
    require(c > sigma > 0 and sigma/c == Q(174, 475), "six-subset cutoff")
    sixth = Q(64, 125)
    require((sigma/c)**2 < sixth**3, "sixth power of cutoff underestimated")
    # The maximum of z*(sigma-c*z) is at z=sigma/(2*c).
    z = sigma/(2*c)
    peak = z*(sigma-c*z)
    require(0 < z < sigma/c and peak == sigma**2/(4*c), "quadratic peak")
    bound = factor*peak*sixth
    require(bound < Q("0.029026624"), "six-subset inflation too large")
    return bound


def lower_witness():
    """One bottom atom, continuous scores above it and iid fair labels.

    Each nonconstant slate has a unique maximum almost surely. Omission
    occurs only on an all-bottom short slate. The two group means and
    Delta vanish, so the normalized second moment gives the actual risk.
    A uniform finite grid above the atom gives the same limit as its
    size grows, since the probability of a tie above the atom goes to zero.
    """
    p = Q(5, 6)
    total = comb(D, M)
    # Two independent M-subsets intersect in j positions. Both are
    # all-bottom iff all 2*M-j scores in their union are bottom draws.
    sizes = range(max(0, 2*M-D), M+1)
    counts = [comb(M, j)*comb(D-M, M-j) for j in sizes]
    require(sum(counts) == total, "intersection law")
    moment = sum(w*p**(2*M-j) for j, w in zip(sizes, counts, strict=True))/total
    excess = R*p**M + R**2*moment/S - p**D/S

    # Independently condition on k bottom draws. The deep norm divided
    # by T is S+R*Pr(all-bottom subset | k) for k<D and zero at k=D.
    direct = R*(1-p**M)
    for k in range(D):
        prob = comb(D, k)*p**k*(1-p)**(D-k)
        direct += prob*(S+R*Q(comb(k, M), total))**2/S
    require(direct == 1+excess, "bottom-atom second moment mismatch")
    return excess


def compare_rmse(inflation, x):
    """Return the sign of the RMSE expression minus x.

    For independent groups with means u,v, the bias before shrinkage
    is zero by compensation. N times their summed sample-mean variance
    is <= T^2*(1+inflation)/4 - u^2/R - v^2/S. The last two terms
    absorb (u+v)^2 by weighted Cauchy. For lambda=sqrt(N)/(1+sqrt(N))
    we have lambda^2/N=(1-lambda)^2. The resulting MSE bound is
    (1+inflation)/(9*(1+sqrt(N))^2).
    """
    require(T**2/4 == Q(1, 9) and R > 0 and S > 0 and R+S == 1, "wrong normalization")
    require(inflation >= 0 and x >= 0, "invalid RMSE comparison")
    left = (1+inflation) - 9*x*x*(N+1)
    if left < 0:
        return -1
    diff = left**2-N*(18*x*x)**2
    return (diff > 0)-(diff < 0)


def rounded_pp(inflation, upward):
    """Round outwards to twelve decimal places in percentage points."""
    require(compare_rmse(inflation, Q(1)) < 0, "RMSE outside display range")
    unit = 10**12
    lo, hi = 0, 100*unit
    while hi-lo > 1:
        mid = (lo+hi)//2
        cmp = compare_rmse(inflation, Q(mid, 100*unit))
        if cmp == 0:
            lo = hi = mid
        elif cmp < 0:
            hi = mid
        else:
            lo = mid
    j = hi if upward else lo
    return f"{j//unit}.{j%unit:012d}"


def rmse(inflation, reported):
    require(0 < reported <= TARGET, "reported RMSE exceeds the requested ceiling")
    require(compare_rmse(inflation, reported) <= 0, "RMSE bound failed")
    return rounded_pp(inflation, True)


def procedure_bounds(sigma, tau):
    lower = lower_witness()
    upper = six_subset(sigma, tau)
    require(lower <= upper, "witness exceeds six-subset bound")
    require(compare_rmse(lower, PROCEDURE_FLOOR) > 0, "bottom-atom RMSE too small")
    require(compare_rmse(upper, SHARP_CEILING) < 0, "six-subset RMSE too large")
    require(SHARP_CEILING < TARGET < COMMON_FLOOR, "target ordering")
    return lower, upper


def verify(doc):
    tops = transfer()
    sigma, tau = inflation_constants(tops)
    ratio = envelope(doc, sigma, tau)
    upper = rmse(doc["inflation"], doc["upper"])
    witness, sharp = procedure_bounds(sigma, tau)
    print(f"Verified {N1}x{M} + {N2}x{D} = 4800 scores, at most {N} labels")
    print(f"Compensation verified on {D*(D+1)//2} blocks and {len(tops)} maximum sizes")
    print(f"Degree {doc['degree']} maximum coefficient ratio {ratio} <= {doc['bound']}")
    print(f"Normalized second moment <= 1 + {doc['inflation']}")
    print(f"Bernstein RMSE ceiling {upper} pp, certified <= 0.0206411 in accuracy units")
    print(f"Six-subset inflation <= {sharp} < 0.029026624")
    print(f"Bottom-atom witness p=5/6, inflation {witness}")
    print(f"Top-omission worst RMSE in [{rounded_pp(witness, False)}, "
          f"{rounded_pp(sharp, True)}] pp")
    print("PASS 0.0203924 < sup_P RMSE_top(P) < 0.0205434 < 0.0206582")
    print("The rank-only common-depth floor is checked separately by check_adaptive.py")


def self_test():
    require(elevate([Q(1), Q(0)], 3) == [1, Q(2, 3), Q(1, 3), 0],
            "linear elevation")
    require([omitted(i) for i in range(6)] == [0, 0, 0, Q(9, 10), Q(9, 10), 1],
            "omission rule")
    # Independent hypergeometric formula for the elevated controls.
    n = 22
    for j, c in enumerate(elevate([omitted(i) for i in range(M+1)], n)):
        exact = sum(omitted(i)*comb(j, i)*comb(n-j, M-i) for i in range(M+1))/comb(n, M)
        require(exact == c, "subset elevation")
    procedure_bounds(*inflation_constants(transfer()))
    try:
        rmse(Q(1), TARGET)
    except ValueError:
        pass
    else:
        raise ValueError("accepted excessive inflation")
    print("PASS elevation, transfer, maximum-size, six-subset, bottom-atom and rejection checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("certificate", type=Path, nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test == bool(args.certificate):
        parser.error("provide top_certificate.json or --self-test")
    try:
        if args.self_test:
            self_test()
        else:
            verify(read_certificate(args.certificate))
    except (OSError, ValueError, TypeError, ArithmeticError, RecursionError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
