"""Exact, constructive allocations for the common-depth comparison.

python3 -B allocation.py 16 8 1/16 --scores 4800
python3 -B allocation.py 2 1 1/3
python3 -B allocation.py --self-test

The returned rational design beats the optimal common-depth *limit*
except in the theorem's equality case. This is a simple construction.
It need not optimize over mixed depths. The optional finite implementation
uses cumulative rounding. Its printed variance bound is valid at that
budget, but its advantage may vanish after rounding. No inference, files,
network or third-party dependencies are used.
"""
import argparse
from fractions import Fraction as Q
from math import comb, ceil, floor


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def norm(z):
    return sum(map(abs, z), Q(0))


def coeff(K, L, d):
    """Coefficients in increasing order of score."""
    return tuple(Q(comb(j, K-1), comb(d, K))-Q(comb(j, L-1), comb(d, L))
                 for j in range(d))


def mass(K, L, d):
    """The change of sign location gives both sums by the hockey-stick identity."""
    k, l = comb(d, K), comb(d, L)
    lo, hi = K-1, d-1
    while lo < hi:
        i = (lo+hi)//2
        if comb(i, K-1)*l > comb(i, L-1)*k:
            hi = i
        else:
            lo = i+1
    return 2*(Q(comb(lo, L), l)-Q(comb(lo, K), k))


def elevate(z, d):
    """Same polynomial in the deeper rank basis, via uniform subsampling."""
    r = len(z)
    require(d >= r and r >= 1, 'invalid depth')
    if d == r:
        return tuple(z)
    den = comb(d, r)
    ans = [Q(0)]*d
    for i, u in enumerate(z):
        if u:
            for j in range(i, i+d-r+1):
                ans[j] += u*Q(comb(j, i)*comb(d-1-j, r-1-i), den)
    require(norm(ans) <= norm(z), 'degree elevation increased mass')
    return tuple(ans)


def objective(groups):
    """Map depth -> (slates per score, tuple of coefficients)."""
    return sum(norm(z)**2/w for w, z in groups.values() if w)


def check(K, L, groups, b):
    cap = sum(w for w, _ in groups.values())
    used = sum(d*w for d, (w, _) in groups.items())
    require(0 < cap <= b and 0 < used <= 1, 'infeasible rates')
    require(all(w > 0 and len(z) == d for d, (w, z) in groups.items()),
            'invalid group')
    m = max(groups)
    actual = tuple(map(sum, zip(*(elevate(z, m) for _, z in groups.values()))))
    require(actual == coeff(K, L, m), 'polynomial identity failed')


def common(K, L, b):
    """Exact finite search with a rational lower bound on the L1 norm."""
    require(type(K) == type(L) == int and K > L > 0 and 0 < b <= 1,
            'use integers K > L > 0 and a label fraction in (0,1]')
    d = K+L
    x = Q(d-1, d)
    lower = 2*(x**L-x**K)
    best = None
    while best is None or d*lower**2 < best[0]:
        val = max(d, Q(1)/b)*mass(K, L, d)**2
        best = min(best, (val, d)) if best else (val, d)
        d += 1
    return best


def construct(K, L, b):
    """Return the common constant, one minimizing depth and a mixed allocation."""
    b = Q(b)
    value, d = common(K, L, b)
    if (K, L) == (2, 1) and b >= Q(1, 3):
        require(value == Q(4, 3) and d == 3, 'exceptional optimum')
        groups = {3: (Q(1, 3), coeff(2, 1, 3))}
        check(K, L, groups, b)
        return value, d, groups
    base = coeff(K, L, d)
    s = norm(base)
    deeper = d+1
    while mass(K, L, deeper) >= s:
        deeper += 1
    candidates = []
    if (K, L, d) == (2, 1, 3):
        compressed = {d: base}
    elif d == K+L:
        compressed = {i: z for i, (_, z) in third_ranks(K, L, b, two=True).items()}
    else:
        # Among adjacent negative pairs use the largest removable mass.
        available, j = max((min(-base[k-1]*d/(d-k), -base[k]*d/k), k)
                           for k in range(1, d))
        require(available > 0, 'negative pair expected')
        v = tuple(-available if i == j else Q(0) for i in range(1, d))
        compressed = {d-1: v, d: tuple(x-y for x, y in zip(base, elevate(v, d)))}
    require(sum(norm(z) for z in compressed.values()) == s, 'changed mass')
    reduced = sum(i*norm(z) for i, z in compressed.items())

    def save(z):
        total = sum(norm(v) for v in z.values())
        mean = sum(i*norm(v) for i, v in z.items())/total
        rate = min(b, 1/mean)
        groups = {i: (rate*norm(v)/total, v) for i, v in z.items() if norm(v)}
        candidates.append(groups)

    save(compressed)
    for higher in sorted({deeper, d+(d+2)//3, 2*d}):
        deep = coeff(K, L, higher)
        new = norm(deep)
        if new >= s:
            continue
        # A cheaper schedule can spend the slack at a more expensive depth.
        target = max(d, 1/b)
        available = s*target-reduced
        require(available > 0 and higher > target, 'common minimum or transfer')
        eps = available/(available+new*(higher-target))
        z = {i: tuple((1-eps)*x for x in v) for i, v in compressed.items()}
        z[higher] = tuple(eps*x for x in deep)
        save(z)
    groups = min(candidates, key=objective)
    check(K, L, groups, b)
    require(len(groups) <= 3 and objective(groups) < value,
            'strict comparison failed')
    return value, d, groups


def integer_design(K, L, b, groups, scores):
    """Round cumulative counts and elevate the coefficients. Return depth -> (n,z)."""
    b = Q(b)
    check(K, L, groups, b)
    m = max(groups)
    require(type(scores) == int and scores >= m, 'increase scores to the largest depth')
    labels = floor(b*scores)
    require(labels >= 1, 'budget must permit a label')
    budget = min(scores-m+1, Q(labels)/b)
    result = transport(groups, budget)
    rates = {d: (Q(n, scores), z) for d, (n, z) in result.items()}
    check(K, L, rates, Q(labels, scores))
    require(sum(n for n, _ in result.values()) <= labels, 'label cap')
    require(objective(result) <= objective(groups)/budget, 'rounding bound')
    return result


def transport(groups, budget):
    """Move coefficient mass to integer capacities at weakly larger depths."""
    remaining = {}
    counts = {}
    coeffs = {}
    cumulative = Q(0)
    for d in sorted(groups, reverse=True):
        w, z = groups[d]
        need = budget*w
        count = ceil(cumulative+need)-ceil(cumulative)
        cumulative += need
        remaining[d] = Q(count)
        counts[d] = count
        coeffs[d] = [Q(0)]*d
        for r in sorted(remaining):
            take = min(need, remaining[r])
            if take:
                lifted = elevate(z, r)
                for i, x in enumerate(lifted):
                    coeffs[r][i] += take/(budget*w)*x
                need -= take
                remaining[r] -= take
            if not need:
                break
        require(not need, 'cumulative rounding transport failed')
    result = {d: (n, tuple(coeffs[d])) for d, n in counts.items() if n}
    return result

def tail_mass(t, m):
    if m <= t+1:
        return Q(0)
    return Q((m-t)*(m-1-t), m*(m-1))


def third_ranks(K, L, b, *, two=False):
    """Use the winner and third-highest ranks. Return rational design rates.

    For two=True, combine the negative contributions into two depth groups
    by degree elevation. Select the cut giving the smallest average depth.
    """
    require(type(K) == type(L) == int and K > L > 0 and 0 < b <= 1,
            'use integers K > L > 0 and a label fraction in (0,1]')
    D = K+L
    total = Q(2*(K-L), D)

    def P(m):
        return tail_mass(L, m)-tail_mass(K, m)

    cut = max(range(L+2, D+1), key=lambda m: (D-m)*P(m))
    u = {D: [Q(0)]*D}
    u[D][-1] = total/2
    for m in range(L+2, D+1):
        prob = P(m)-P(m-1)
        t = L*(m-L-1)-K*max(m-K-1, 0)
        require(prob == Q(2*t, m*(m-1)*(m-2)) > 0, 'third rank weights')
        v = [Q(0)]*m
        v[-3] = -prob
        dest = m if not two else (cut if m <= cut else D)
        if dest not in u:
            u[dest] = [Q(0)]*dest
        u[dest] = [x+y for x, y in zip(u[dest], elevate(v, dest))]
    mean = sum(i*norm(z) for i, z in u.items())/total
    saved = (D-mean)/D
    require(sum(norm(z) for z in u.values()) == total and P(D) == total/2,
            'total weight changed')
    pairs = [cut] if two else range(2, D)
    for m in pairs:
        require(P(m)/(2*(K-L)) >= Q(max(2*m-D-1, 0), 2*m*(m-1)), 'Jensen')
    exact = (D-cut)*P(cut) if two else sum(P(i) for i in range(2, D))
    require(saved == exact/(2*(K-L)), 'average depth')
    if not two:
        def harmonic(r):
            return sum((Q(1, j) for j in range(1, r+1)), Q(0))
        exact = harmonic(D-1)+Q(1, 2)-(K*harmonic(K)-L*harmonic(L))/(K-L)
        r = D//2
        worst = harmonic(2*r)-harmonic(r)-Q(1, 2)
        require(saved == exact and saved >= worst, 'harmonic identity')
        require(K-L > 2 or saved == worst, 'least saving')
    rate = min(Q(b), 1/mean)
    groups = {i: (rate*norm(z)/total, tuple(z)) for i, z in u.items()}
    check(K, L, groups, b)
    return groups


def equal_votes(K, L, scores, labels, *, two=False):
    """Round the third-rank design while keeping the weight of each vote equal.

    Returns depth -> (number of slates, rational coefficient tuple).
    The estimate is the sum of depth-specific signed centers.
    """
    require(type(scores) == type(labels) == int and scores >= K+L and labels > 0,
            'pass integer caps with scores >= K+L and labels >= 1')
    raw = third_ranks(K, L, Q(1), two=two)
    D = K+L
    total = Q(2*(K-L), D)
    ratio = {d: norm(z)/total for d, (_, z) in raw.items()}
    mean = sum(d*q for d, q in ratio.items())
    mass = {}
    cumulative = Q(0)
    for j in range(D, 0, -1):
        cumulative += ratio.get(j, 0)
        mass[j] = cumulative

    def cost(n):
        return sum(ceil(n*w) for w in mass.values())

    lo, hi = 1, min(labels, floor(scores/mean))
    while lo < hi:
        mid = (lo+hi+1)//2
        if cost(mid) <= scores:
            lo = mid
        else:
            hi = mid-1
    N = lo
    require(cost(N) <= N*mean+K-2, 'integer overhead')
    require(cost(N) <= scores and (N == labels or cost(N+1) > scores), 'integer budget')
    weights = {d: (N*ratio[d], z) for d, (_, z) in raw.items()}
    out = transport(weights, Q(1))
    require(sum(n for n, z in out.values()) == N and
            sum(n*d for d, (n, z) in out.items()) == cost(N), 'rounded cost')
    require(all(norm(z)/n == total/N for n, z in out.values()), 'equal votes')
    check(K, L, {d: (Q(n, scores), z) for d, (n, z) in out.items()},
          Q(labels, scores))
    require(objective(out) == total**2/N, 'integer variance bound')
    return out


def check_smoothing(m, d, j):
    """Test the urn identity in the degree m-1 basis via separate beta integrals."""
    p = [Q(comb(m-1, r)*comb(d, r+1), comb(m+d-1, d-1))
         for r in range(min(m, d))]
    require(sum(p) == 1 and sum((r+1)*w for r, w in enumerate(p)) == Q(m*d, m+d-1),
            'effective depth')
    direct = tuple(Q(d*comb(m-1, i)*comb(d-1, j-1),
                     (m+d-1)*comb(m+d-2, i+j-1)) for i in range(m))
    pieces = []
    for r, weight in enumerate(p):
        z = tuple(weight*Q(comb(j-1, k)*comb(d-j, r-k), comb(d-1, r))
                  for k in range(r+1))
        pieces.append(elevate(z, m))
    require(direct == tuple(map(sum, zip(*pieces))), 'kernel identity')


def self_test():
    identities = 0
    for m in range(1, 10):
        for d in range(1, 15):
            for j in range(1, d+1):
                check_smoothing(m, d, j)
                identities += 1
    # The exceptional cubic divided by sqrt(3) has coefficients
    # -20 x + 60 x^2 - 40 x^3. Integrate against every small rank.
    for d in range(1, 25):
        for j in range(1, d+1):
            a = Q(j, d+1)
            c = a*Q(j+1, d+2)
            e = c*Q(j+2, d+3)
            v = -20*a+60*c-40*e
            require(v == Q(20*j*(d+1-j)*(2*j-d-1), (d+1)*(d+2)*(d+3))
                    and 3*v**2 <= d, 'exceptional cubic failed')
    cases = 0
    for K in range(2, 9):
        for L in range(1, K):
            for d in range(K, 3*(K+L)):
                require(mass(K, L, d) == norm(coeff(K, L, d)), 'mass formula')
            for b in [Q(1), Q(1, 3), Q(1, K+L), Q(1, K+L+2), Q(3, 49)]:
                value, d, groups = construct(K, L, b)
                brute = min((max(j, 1/b)*mass(K, L, j)**2, j) for j in range(K, 80))
                require((value, d) == brute, 'common minimum')
                equal = (K, L) == (2, 1) and b >= Q(1, 3)
                require((objective(groups) == value) == equal, 'strictness')
                for G in [max(max(groups), ceil(1/b)), 119, 4800]:
                    integer_design(K, L, b, groups, G)
                cases += 1
            for two in [True, False]:
                rounded = equal_votes(K, L, 4800, 300, two=two)
                require(not two or len(rounded) <= 2, 'too many depths')
    special = equal_votes(16, 8, 4800, 300)
    require(sum(n for n, _ in special.values()) == 246 and
            sum(d*n for d, (n, _) in special.items()) == 4784, 'doubling example')
    print('PASS', identities, 'smoothing identities, cubic dual,', cases,
          'allocations and', 3*cases, 'integer transports and 57 equal-vote designs')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('K', type=int, nargs='?')
    parser.add_argument('L', type=int, nargs='?')
    parser.add_argument('b', type=Q, nargs='?')
    parser.add_argument('--scores', type=int)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    K, L, b = args.K, args.L, args.b
    if K is None or L is None or b is None:
        parser.error('pass K L b, e.g. 16 8 1/16')
    try:
        value, d, groups = construct(K, L, b)
        print('common minimum', float(value), 'at', d)
        print('constructed objective', float(objective(groups)))
        for j, (w, z) in sorted(groups.items()):
            print('depth', j, 'slates/score', float(w), 'coefficient mass', float(norm(z)))
        if args.scores is not None:
            menu = integer_design(K, L, b, groups, args.scores)
            print('rounded counts', {d: n for d, (n, _) in menu.items()})
            print('worst unbiased variance', float(objective(menu)/4))
            B = floor(args.scores*b)
            if args.scores >= K+L and B:
                for two in [True, False]:
                    menu = equal_votes(K, L, args.scores, B, two=two)
                    print('third highest', 'two depths' if two else 'all depths',
                          {d: n for d, (n, _) in menu.items()})
                    print('worst unbiased variance', float(objective(menu)/4))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
