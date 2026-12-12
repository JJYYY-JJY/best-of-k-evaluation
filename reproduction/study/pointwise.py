"""Sharp bounds for all longer budgets from exact expected short accuracies.

Pure Python rational arithmetic, with signed brackets for all switch points.
Only interior short curves are needed for the panels in this study. A lower
dimensional moment vector may have a boundary solution with fewer switches.
"""
from fractions import Fraction as Q
from math import lcm

BITS = 64
DEN = 1 << BITS


def solve(rows):
    """Solve an exact nonsingular augmented linear system."""
    n = len(rows)
    for i in range(n):
        k = next((j for j in range(i, n) if rows[j][i]), None)
        if k is None:
            raise ValueError("Singular system, check for a boundary curve")
        rows[k], rows[i] = rows[i], rows[k]
        pivot = rows[i][i]
        rows[i] = [v / pivot for v in rows[i]]
        for j in range(n):
            if i != j and (a := rows[j][i]):
                rows[j] = [v-a*u for v, u in zip(rows[j], rows[i])]
    return [row[-1] for row in rows]


def polynomials(v):
    """[ceil(m/2)/floor(m/2)] Pade approximant of exp(-sum v_k z^k/k)."""
    m = len(v)
    l, s = (m+1)//2, m//2
    c = [Q(1)]
    for j in range(1, m+1):
        c.append(-sum(Q(v[i-1])*c[j-i] for i in range(1, j+1))/j)
    den = [Q(1)] + solve([[c[j-i] for i in range(1, s+1)]+[-c[j]]
                         for j in range(l+1, m+1)])
    prod = [sum(den[i]*c[j-i] for i in range(min(j, s)+1))
            for j in range(m+1)]
    assert all(x == 0 for x in prod[l+1:])
    return prod[:l+1], den


def isolate(a):
    """Bracket simple real roots in (0,1). Coefficients in descending order."""
    deg = len(a)-1
    if not deg:
        return []
    common = lcm(*(x.denominator for x in a))
    A = [int(x*common) for x in a]
    # Multiply P(t / DEN) by DEN**deg.
    def value(t):
        z = A[0]
        for i in range(1, deg+1):
            z = z*t+(A[i] << (BITS*i))
        return z
    deriv = [x*(deg-i) for i, x in enumerate(A[:-1])]
    separators = [0]+[x for x, _ in isolate(deriv)]+[DEN]
    out = []
    for lo, hi in zip(separators, separators[1:]):
        a0 = value(lo)
        if a0*value(hi) >= 0:
            raise ValueError("No simple interior bracket. Check feasibility or raise BITS.")
        while hi-lo > 1:
            mid = (hi+lo)//2
            b = value(mid)
            if not b:
                lo = hi = mid
            elif b*a0 < 0:
                hi = mid
            else:
                lo = mid
        assert value(lo)*value(hi) <= 0
        out.append((lo, hi))
    return out


def switches(accuracies, upper):
    """Return disjoint dyadic brackets for descending switches."""
    v = [(1-x if upper else x) for x in accuracies]
    if not v:
        raise ValueError("Supply at least one exact accuracy")
    num, den = polynomials(v)
    roots = [isolate(a)[::-1] for a in (num, den)]
    s = [roots[j % 2][j//2] for j in range(len(v))]
    if not (DEN > s[0][1] and s[-1][0] > 0 and
            all(s[i][0] > s[i+1][1] for i in range(len(s)-1))):
        raise ValueError("No interlacing. Check that the curve is interior.")
    for k, x in enumerate(accuracies, 1):
        a, b = evaluate(s, upper, k)
        assert a <= x <= b
    return s


def evaluate(s, upper, k):
    """Outward enclosures of lower / upper extremal A_k."""
    if k < 1:
        raise ValueError("Positive budget required")
    v = DEN**k
    a = b = int(upper)*v
    for j, (lo, hi) in enumerate(s):
        if (j+int(upper)) % 2 == 0:
            a += lo**k
            b += hi**k
        else:
            a -= hi**k
            b -= lo**k
    assert 0 <= b-a <= len(s)*k*DEN**(k-1)
    return Q(a, v), Q(b, v)


def interval(A, targets):
    """Return brackets for both sharp endpoints from an interior short curve.

    Pass exact probabilities, never estimated or inconsistent sample means.
    Each returned value is ((lower_left, lower_right), (upper_left, upper_right)).
    """
    lo, hi = switches(A, False), switches(A, True)
    return {k: (evaluate(lo, False, k), evaluate(hi, True, k)) for k in targets}
