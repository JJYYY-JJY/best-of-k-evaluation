"""A rational enclosure of the bounded-normal-mean risk constant.

Run 'python3 -B check_factor.py' with Python 3.11+ (standard library only).
For t in [-1,1] observe a*t + N(0,1). Let M(a) be minimax squared error
for t. This verifies the finite steps bounding inf_a (1+a*a)*M(a).

The proof in the paper supplies the analytic strip bound, interpolation,
and the two unbounded end regimes. No table, optimizer, numerical library
or floating-point elementary function is used by this verifier.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial, lcm
import sys

LOW = Q('0.802176152724')
HIGH = Q('0.802176152725')
A = Q('1.6026215')
P = Q('0.32713880854533')
STEP = 32
RADIUS = 15
END = RADIUS * STEP
ERROR = Q(1, 10**14)
BITS = 120
SCALE = 1 << BITS
EPS = SCALE >> 90
REDUCE = 20
ORDER = 8


def require(test, reason):
    if not test:
        raise ArithmeticError(reason)


def constants():
    require(Q(4, 5) < LOW < HIGH < 1, "constant ordering")
    require(0 < A < Q(17, 10) and 0 < P < Q(1, 2), "upper witness")
    require(2 + 8*A + 8*A*A < 40, "risk curvature")
    # a <= 3/5: the symmetric two-point prior gives at least exp(-a^2).
    require(1-Q(3, 5)**4 > LOW, "low precision")
    # a >= 5: weighted information bound with b = 4.
    require(26 > LOW*(5+25*Q(15, 14)) and 1 > LOW*Q(15, 14), "high precision")
    # Lower bounds on exp(38) and exp(50), sufficient for analytic errors.
    def partial(x):
        return sum(Q(x**j, factorial(j)) for j in range(80))
    require(6*STEP > 38*5 and RADIUS-5 == 10, "strip or cutoff")
    require(36/(partial(38)-1)+Q(8, 10)/partial(50) < ERROR, "quadrature")
    # Range reduction to x/2^20 <= 2^-12. Horner has <= 2/S error
    # per step. Each squaring at most doubles error and adds 1/S.
    require(Q((RADIUS+5)**2, 2 << REDUCE) <= Q(1, 4096), "exp range")
    error = Q(2*ORDER+1, SCALE) + Q(1, 4096**(ORDER+1)*factorial(ORDER+1))
    require((1 << REDUCE)*error < Q(EPS, SCALE), "exp rounding")


def exp_bounds(num, den):
    """Enclose SCALE*exp(-num/den) for 0 <= num/den <= 200."""
    require(0 <= num <= 200*den and den > 0, "Gaussian exponent")
    u = (num << (BITS-REDUCE)) // den
    v = SCALE
    for i in range(ORDER, 0, -1):
        v = SCALE - ((u*v >> BITS) // i)
    for _ in range(REDUCE):
        v = (v*v) >> BITS
    return max(0, v-EPS), min(SCALE, v+EPS)


@lru_cache(maxsize=32)
def density(mu):
    """Unnormalized Gaussian kernel at k/STEP, -END <= k <= END."""
    require(abs(mu) <= 5, "shift")
    if mu < 0:
        return density(-mu)[::-1]
    d = mu.denominator
    v = STEP*mu.numerator
    den = 2*(STEP*d)**2
    return tuple(exp_bounds((k*d-v)**2, den) for k in range(-END, END+1))


def prior(x):
    """Mass p at EACH endpoint, q at EACH half-point and the rest at 0."""
    if x < Q('2.1'):
        u = x - Q('1.60262')
        return min(Q(1, 2), Q('.327139')-Q('.146')*u+Q('.15')*u**2), Q(0)
    if x < Q('2.4'):
        return Q(1, 4), Q(1, 16)
    return Q(3, 16), Q(3, 16)


def weights(p, q):
    require(min(p, q, 1-2*p-2*q) >= 0, "prior")
    d = lcm(p.denominator, q.denominator)
    x, y = int(p*d), int(q*d)
    return d, (x, y, d-2*x-2*y, y, x)


def normalizer():
    # Compare to the same quadrature for the standard normal density.
    # This avoids any numerical value for pi.
    lo, hi = map(sum, zip(*density(Q(0))))
    require(0 < lo <= hi, "normalizer")
    return (1-ERROR)/hi, (1+ERROR)/lo


def lower(a, p, q, scale):
    """Minimizing the loss at each node is monotone in every mass."""
    den, (x, y, z, _, _) = weights(p, q)
    zero = density(Q(0))
    full = density(a)
    half = density(a/2) if y else zero
    total = 0
    # Symmetric prior, even loss integrand. Negative shifts reverse arrays.
    for k in range(END, 2*END+1):
        j = 2*END-k
        fp, fm = x*full[k][0], x*full[j][0]
        hp, hm = y*half[k][0], y*half[j][0]
        m0 = fp + fm + hp + hm + z*zero[k][0]
        m1 = 2*(fp - fm) + hp - hm
        m2 = 4*(fp + fm) + hp + hm
        if m0:
            gap = m2*m0 - m1*m1
            require(gap >= 0, "variance")
            total += (1 if k == END else 2)*(gap//(4*den*m0))
    return total*scale - ERROR


def upper_estimator():
    """Bound the posterior mean for the three-point prior at A."""
    den, (x, _, z, _, _) = weights(P, Q(0))
    full = density(A)
    zero = density(Q(0))
    table = []
    for k in range(2*END+1):
        fp, fm = x*full[k][0], x*full[2*END-k][0]
        base = fp+fm+z*zero[k][0]
        # Exact weights add at most 2*EPS*den in all. The distance
        # between the old and added means is <= 2.
        table.append((base, fp-fm, 4*EPS*den))
    return table


def upper(t, scale, table):
    """Upper bound the risk at a fixed t of the SAME analytic estimator."""
    require(0 <= t <= 1, "upper parameter")
    n, d = t.numerator, t.denominator
    total = 0
    for (m0, m1, err), (_, weight) in zip(table, density(A*t), strict=True):
        if not m0:
            total += 4*weight
        else:
            b = d*m0
            c = min(2*b, abs(n*m0-d*m1)+d*err)
            total += (weight*c*c + b*b-1)//(b*b)
    return total*scale + ERROR


def cover(left, right, passes, depth=0):
    """Every successful leaf is a closed interval. Never skip a failed leaf."""
    require(left < right and depth <= 32, "unresolved parameter interval")
    if passes(left, right):
        return 1, depth
    mid = (left+right)/2
    x, dx = cover(left, mid, passes, depth+1)
    y, dy = cover(mid, right, passes, depth+1)
    return x+y, max(dx, dy)


def check():
    constants()
    sl, su = normalizer()

    def below(l, r):
        # Hold the prior fixed on BOTH endpoints of this interval.
        p, q = prior((l+r)/2)
        return all(lower(a, p, q, sl) > LOW/(1+a*a) + (r-l)**2/2
                   for a in (l, r))

    cuts = (Q('0.6'), Q('2.1'), Q('2.4'), Q(5))
    require(cuts[0] == Q(3, 5) and cuts[-1] == 5, "coverage")
    bounds = [cover(l, r, below) for l, r in zip(cuts, cuts[1:])]
    table = upper_estimator()

    @lru_cache(maxsize=None)
    def risk(t):
        return upper(t, su, table)

    def above(l, r):
        return max(risk(l), risk(r)) + 5*(r-l)**2 < HIGH/(1+A*A)

    cells, depth = cover(Q(0), Q(1), above)
    print('Lower bound: leaves and maximum bisection depth by range', bounds)
    print('Upper bound: leaves and maximum bisection depth', (cells, depth))
    print('PASS bounded normal constant:', LOW, '< kappa <', HIGH)
    return LOW, HIGH


if __name__ == '__main__':
    try:
        check()
    except ArithmeticError as exc:
        sys.exit('FAIL: ' + str(exc))
