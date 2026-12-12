#!/usr/bin/env python3
"""Exact check of one mixed-depth design for Delta = A16 - A8 (Python 3.9+).

    python3 check_mixture.py
    python3 check_mixture.py --fractions    # include exact error fractions
    python3 check_mixture.py --self-test

Take 104 independent ranked slates of depth 15 and 135 of depth 24.
Use ascending ranks, independent uniform tie breaking, one queried label
per slate, and fresh independent rank choices. design() returns two signed
integer ticket vectors. Within each depth, draw j with probability proportional
to abs(ticket[j]) and vote sign(ticket[j]) * (2*Y[j]-1). Index 0 is rank 1.
Sum the 239 votes and increase for a positive sum. No tie can occur.

This checks the density identity, fixed budgets, worst squared error and a
uniform majority-error guarantee. Common-depth comparison thresholds are
given reference values. This file neither reads results nor optimizes depths.
"""
import argparse
from fractions import Fraction as Q
from math import comb, isqrt, lcm
import sys

A, B = 104, 135
N = A+B
MARGIN = (Q(353, 10000), Q(707, 20000))  # brackets the 5% boundary
COMMON_RMSE, COMMON_MARGIN = Q("0.0206582"), Q("0.0385666")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def density_sum(z):
    """Power coefficients, padded to degree 23, of the weighted rank densities."""
    d = len(z)
    p = [Q(0)]*24
    for i, weight in enumerate(z):
        # Rank i+1 has density d*C(d-1,i)*u**i*(1-u)**(d-1-i).
        a = weight*d*comb(d-1, i)
        for k in range(d-i):
            p[i+k] += a*comb(d-1-i, k)*(-1)**k
    return tuple(p)


def tickets(z):
    den = lcm(*(x.denominator for x in z))
    t = tuple(x.numerator*(den//x.denominator) for x in z)
    total = sum(map(abs, t))
    norm = sum(map(abs, z))
    require(total > 0 and all(Q(a, total) == b/norm for a, b in zip(t, z)),
            "incorrect rank probabilities")
    return t


def design():
    """The shallow negative vector has two atoms. Lift it to depth 24."""
    require((15*A+24*B, N) == (4800, 239) and N <= 300, "budget mismatch")
    c = tuple(Q(comb(j-1, 15), comb(24, 16)) - Q(comb(j-1, 7), comb(24, 8))
              for j in range(1, 25))
    def lift(i, j):
        return Q(comb(j-1, i-1)*comb(24-j, 15-i), comb(24, 15))
    w = tuple((lift(11, j)+9*lift(13, j))/10 for j in range(1, 25))
    v = tuple(Q(1, 10) if i == 11 else Q(9, 10) if i == 13 else Q(0)
              for i in range(1, 16))
    require(sum(w) == 1 and density_sum(w) == density_sum(v), "degree elevation failed")
    moved = Q(208, 717)
    z15 = tuple(-moved*x for x in v)
    z24 = tuple(x + moved*y for x, y in zip(c, w))
    require(max(z24[:-1]) <= 0 and z24[-1] == Q(1, 3), "sign of deep vector")
    # Independently check both polynomials in the monomial basis.
    g = tuple(16 if i == 15 else -8 if i == 7 else 0 for i in range(24))
    require(tuple(x+y for x, y in zip(density_sum(z15), density_sum(z24))) == g
            and sum(z15)+sum(z24) == 0, "incorrect target contrast")
    s15, s24 = sum(map(abs, z15)), sum(map(abs, z24))
    require((s15, s24) == (moved, Q(2, 3)-moved), "wrong signed masses")
    require(s15/(2*A) == s24/(2*B) == Q(1, 717) == Q(1, 3*N),
            "unequal vote weights")
    require((s15**2/A+s24**2/B)/4 == Q(N, 717**2) == Q(1, 2151) < Q(1, 1800),
            "unbiased worst variance")
    return tickets(z15), tickets(z24)


def product(x, y):
    """Multiply a+b*sqrt(N) in the rational quadratic field."""
    a, b = x
    c, d = y
    return (a*c+N*b*d, a*d+b*c)


def risk():
    """Certify exact worst MSE, and outward rational bounds on its square root.

    Let x,y be the two group vote means, r=A/N and s=B/N. Then
    r*x+s*y=3*Delta. Unshrunk variance is (1-r*x^2-s*y^2)/(9*N).
    With beta=sqrt(N)/(1+sqrt(N)), R=beta^2/(9*N)=(1-beta)^2/9,
    so the shrunk risk is R*(1-r*s*(x-y)^2). Equality at x=y=0
    is attainable with independent fair labels at every rank.
    """
    beta = Q(N, N-1), -Q(1, N-1)
    bias = 1-beta[0], -beta[1]
    require(product(beta, (1, 1)) == (0, 1), "shrinkage factor")
    R = tuple(a/(9*N) for a in product(beta, beta))
    require(R == tuple(a/9 for a in product(bias, bias)) and
            product(R, (9*(N+1), 18)) == (1, 0), "squared risk identity")
    r, s = Q(A, N), Q(B, N)
    require((r-r*r, -2*r*s, s-s*s) == (r*s, -2*r*s, r*s) and r*s > 0,
            "variance decomposition")
    scale = 10**20
    t = isqrt(N*scale**2)
    low, high = Q(t, scale), Q(t+1, scale)
    require(low**2 < N < high**2, "square-root enclosure")
    lo, hi = 1/(3*(1+high)), 1/(3*(1+low))
    require(hi**2 < COMMON_RMSE**2, "RMSE comparison failed")
    return R, lo, hi


def fair_tail(m, k, a, b, tie=True):
    """Numerator and denominator of P[Bin(m,a/b)<k] + P[Bin=k]/2.
    Set tie=False to include all mass at k (odd total vote count).

    The interior probability satisfies 0<a<b. A zero-size binomial is
    deterministic. The recurrence works with integer masses over b**m.
    """
    if k < 0:
        return 0, 1
    if k > m:
        return 1, 1
    if not m:
        return (1, 2) if tie else (1, 1)
    require(0 < a < b, "expected a strictly interior probability")
    fail = b-a
    term = fail**m
    below = 0
    for j in range(k):
        below += term
        term, rem = divmod(term*(m-j)*a, (j+1)*fail)
        require(rem == 0, "binomial recurrence")
    if not tie:
        return below+term, b**m
    return 2*below+term, 2*b**m


def worst_tail(n, mean):
    """Exact maximum for independent Bernoulli votes with average p >= mean.

    Error (fair tie) decreases weakly in each success probability, so the
    maximum over this region occurs on the boundary. Fix a maximizer there
    with the fewest interior entries. For two entries x,y, symmetry and
    separate affinity give a+b*(x+y)+c*x*y. Holding x+y fixed, if c>0
    unequal interiors improve by equalizing. If c<0, moving to an endpoint
    improves them. For c=0 the latter move reduces the number of interiors.
    Hence all interior entries are equal. Enumerate ones and interiors,
    with all other probabilities zero. This is a relaxation of the vote
    model, so the result is an upper bound for the actual two-depth rule.
    """
    require(n > 0 and 0 <= mean <= 1, "bad tail parameters")
    total = n*mean
    a, b = total.numerator, total.denominator
    best_num, best_den = -1, 1
    maximizer = None
    count = ties = 0
    for ones in range(a//b+1):
        left = a-b*ones
        # The common interior probability is left/(b*m). A deterministic
        # vector occurs only when left=0 and then m must be zero.
        sizes = range(left//b+1, n-ones+1) if left else (0,)
        for m in sizes:
            numerator, denominator = fair_tail(m, n//2-ones, left, b*m, tie=(n % 2 == 0))
            count += 1
            gap = numerator*best_den-best_num*denominator
            if gap > 0:
                best_num, best_den = numerator, denominator
                maximizer = ones, m, n-ones-m
                ties = 1
            elif gap == 0:
                ties += 1
    # Independent count. For each possible integer number of ones and
    # zeros strictly below their totals, the remainder must be interior.
    expected = ((a+b-1)//b)*((n*b-a+b-1)//b) + int(a % b == 0)
    require(count == expected and ties > 0, "incomplete extremal enumeration")
    return Q(best_num, best_den), maximizer, ties, count


def percent(x, up=False):
    """Round 100*x outwards to twelve decimal places."""
    unit = 10**12
    v, remainder = divmod(100*unit*x.numerator, x.denominator)
    v += int(up and remainder != 0)
    return f"{v//unit}.{v%unit:012d}"


def check_attainment(delta, t15, t24, error):
    """The relaxed maximum is attainable for this design at both margins.

    Use S uniform on [0,1], E[2Y-1 | S=u] = a + b*u^8, independently
    across candidates. The weighted eighth moment at the two shallow ranks is 5772/24035.
    Negating the profile handles the opposite direction.
    """
    b = 12*delta
    a = -3*delta - b*Q(5772, 24035)
    require(max(abs(a), abs(a+b)) <= 1, "invalid accuracy profile")
    require(b*(Q(16, 24)-Q(8, 16))/2 == delta, "wrong witness contrast")
    for t in (t15, t24):
        total = sum(map(abs, t))
        poly = density_sum(tuple(Q(x, total) for x in t))
        mean = sum(x*(a/(i+1)+b/(i+9)) for i, x in enumerate(poly))
        require(mean == 3*delta, "vote means do not match")
    # Direct binomial sum, independent of the enumeration recurrence.
    p = (1+3*delta)/2
    u, v = p.numerator, p.denominator
    tail = sum(comb(N, j)*u**j*(v-u)**(N-j) for j in range(N//2+1))
    require(N % 2 == 1 and Q(tail, v**N) == error, "witness does not attain the bound")


def verify(fractions=False):
    t15, t24 = design()
    R, lo, hi = risk()
    print("PASS: 104*15 + 135*24 = 4800 scores, 239 labels <= 300")
    print("Unbiased sum(V)/717, worst variance 1/2151")
    print(f"Shrunk worst MSE 1/[9(1+sqrt(239))^2] = {R[0]} - ({-R[1]})*sqrt(239)")
    print(f"Shrunk worst RMSE [{percent(lo)}, {percent(hi, True)}] pp < 2.06582 pp")
    if fractions:
        print("Signed tickets at d=15:", t15)
        print("Signed tickets at d=24:", t24)
    passed = []
    for delta in MARGIN:
        # Count votes in the correct direction. Negating all votes for a
        # negative contrast gives the same lower bound on the average p.
        p = (1+3*delta)/2
        error, maximizer, ties, count = worst_tail(N, p)
        check_attainment(delta, t15, t24, error)
        relation = "<" if error < Q(1, 20) else ">="
        print(f"Separation {percent(delta).rstrip('0')} pp, p={p}, {count} extremal count vectors")
        print(f"  maximizing (ones, interior, zeros)={maximizer}, maximizers={ties}")
        print(f"  attained worst error [{percent(error)}, {percent(error, True)}]% "
              f"{relation} 5%")
        if fractions:
            print("  exact error:", error)
        if error < Q(1, 20):
            passed.append(delta)
    require(passed == [MARGIN[1]] and min(passed) < COMMON_MARGIN, "no strict decision improvement")
    print(f"PASS: {percent(min(passed)).rstrip('0')} pp suffices for both signs, below 3.85666 pp")


def self_test():
    design()
    risk()
    for m in range(8):
        for k in range(-1, m+2):
            for a in (1, 2, 4):
                value = sum((2 if j < k else int(j == k))*comb(m, j)*a**j*(5-a)**(m-j)
                            for j in range(m+1))
                require(Q(*fair_tail(m, k, a, 5)) == Q(value, 2*5**m), "tail check")
    for j in range(9):
        p = Q(j, 8)
        error, _, ties, count = worst_tail(2, p)
        require(error == 1-p and count == ties, "two-vote identity")
    require(worst_tail(4, Q(3, 4))[0] == Q(5, 32), "four-vote check")
    require(worst_tail(3, Q(3, 4))[0] == Q(5, 32), "odd vote tail")
    print("PASS: synthetic arithmetic checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fractions", action="store_true", help="show tickets and exact tails")
    mode.add_argument("--self-test", action="store_true", help="run small arithmetic checks")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
        else:
            verify(args.fractions)
    except (ValueError, ArithmeticError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
