"""Two-budget rates for the winner and third-highest decomposition.

python3 -B check_rates.py --self-test
python3 -B check_rates.py 16 8 1/16

The continuous-rate problem in Appendix F of the main paper (Corollary 8
of the extended edition) restricts exact representations to depths at most
D=K+L and mass s_D. The paper proves
the optimality of the representation. For fixed K,L,b this script gives an
explicit feasible plan and a rational lower bound. The printed interval
uses D*s_D^2 as unit, equal to the best common-depth objective for bD>=1.
It does not describe a rounded finite schedule.
"""
import argparse
from fractions import Fraction as Q
from math import comb, isqrt

from allocation import check, norm, objective, require, third_ranks


def root_down(x, bits=80):
    """Rational lower bound on a nonnegative square root."""
    require(x >= 0, 'negative radicand')
    return Q(isqrt((x.numerator << (2*bits))//x.denominator), 1 << bits)


def rates(K, L, b, tol=Q(1, 10**14)):
    """Return lower, upper, groups, price. Risk constants are unnormalized.

    groups[d] gives a rational rate and the full vector of rank coefficients.
    The search selects a trial price. Only the two exact budget checks and
    matching primal and dual objective values certify a result.
    """
    b = Q(b)
    require(0 < b <= 1 and tol > 0, 'use a positive tolerance and 0 < b <= 1')
    old = third_ranks(K, L, b)
    S = Q(2*(K-L), K+L)
    q = {m: norm(z)/S for m, (_, z) in old.items()}
    require(sum(q.values()) == 1 and min(q.values()) > 0, 'depth mass')
    lo, hi = Q(0), Q(1)
    for i in range(100):
        a = lo if i == 0 else hi if i == 1 else (lo+hi)/2
        prices = {m: a*m+(1-a)/b for m in q}
        r = {m: root_down(p) for m, p in prices.items()}
        require(all(0 < r[m]**2 <= prices[m] for m in r), 'root direction')
        lower = (S*sum(q[m]*r[m] for m in q))**2
        raw = {m: q[m]/r[m] for m in q}
        scores = sum(m*v for m,v in raw.items())
        labels = sum(raw.values())/b
        # Scaling by the larger cost enforces both inequalities even if
        # the trial price or its estimated slope is inaccurate.
        scale = max(scores, labels)
        w = {m: (raw[m]/scale, z) for m,(_,z) in old.items()}
        upper = objective(w)
        require(0 < lower <= upper, 'reversed interval')
        if upper <= (1+tol)*lower:
            check(K,L,w,b)
            require(lower <= objective(old), 'equal-weight comparison')
            if objective(old) < upper:
                w, upper = old, objective(old)
            return lower, upper, w, a
        if scores > labels:
            lo = a
        else:
            hi = a
    raise ArithmeticError('trial prices did not reach the requested tolerance')


def integral(m,j,r):
    """Integrate b_{m,j}(x) ((r-x)_+/(1-x))^2 by expanding (1-x)."""
    return m*comb(m-1,j-1)*sum(
        (-1)**i*comb(m-j-2,i)*2*r**(i+j+2)/((i+j)*(i+j+1)*(i+j+2))
        for i in range(m-j-1))


def limiting(rho):
    """Enclose the two moments and the large-label optimal constant."""
    x = root_down(rho)
    y = root_down(1-rho)
    t = Q(1, 1 << 80)
    def positive(a,b):
        return Q(11,6)-4/(3*(a+b))
    def negative(a,b):
        return Q(23,30)+4/(15*a*b*(a+b))
    low = positive(x,y)
    high = positive(x+t,y+t)
    require(low > 0, 'positive moment')
    return low**2, high**2, negative(x+t,y+t)/high, negative(x,y)/low


def show(lo,hi,n=12):
    scale = 10**n
    def f(k):
        return f'{k//scale}.{k%scale:0{n}d}'
    return '['+f(lo*scale//1)+', '+f(-(-hi*scale//1))+']'


def self_test():
    counts = 0
    for m in range(3,21):
        for r in (Q(1,7), Q(1,2), Q(6,7)):
            for j in range(1,m-1):
                val = integral(m,j,r)
                require(val >= r**m and (val == r**m) == (j == m-2), 'rank integral')
                counts += 1
    cases = 0
    for D in range(3,16):
        distributions = []
        for L in range(1,(D-1)//2+1):
            K = D-L
            old = third_ranks(K,L,Q(1))
            mass = Q(2*(K-L),D)
            q = {m: norm(z)/mass for m,(_,z) in old.items()}
            cdf = [sum(p for m,p in q.items() if m <= k) for k in range(1,D+1)]
            distributions.append(cdf)
            for m, f in enumerate(cdf[:-1], start=1):
                x = Q(m, D)
                if K-L <= 2:
                    require(f <= max(0, x-Q(1,2))/x**2, 'closest-pair dominance')
                if K == 2*L:
                    limit = (max(0,x-Q(1,3))**2-max(0,x-Q(2,3))**2)*3/(2*x**2)
                    require(f <= limit, 'doubling dominance')
            mean = sum(m*p for m,p in q.items())
            for b in (Q(1,D+1), 1/mean, Q(3,2*D), Q(1)):
                lower, upper, w, a = rates(K,L,b)
                require(upper == objective(w) and lower <= upper, 'plan')
                if b*mean <= 1:
                    require(upper == mass**2/b, 'label-limited optimum')
                cases += 1
        require(all(x >= y for f in distributions for x,y in
                    zip(f,distributions[-1],strict=True)), 'worst pair')
    for cap in [Q(1,16), Q(1,19), Q(1,24)]:
        l,u,g,a = rates(16,8,cap)
        if cap == Q(1,16):
            require(a == 1, 'score endpoint')
            unit = Q(4*(16-8)**2, 16+8)
            require(Q('0.79399031') < l/unit <= u/unit < Q('0.79399032'),
                    'eight-to-sixteen continuous objective')
            print('K=16 L=8 b=1/16, optimized ratio in',show(l/unit,u/unit))
        if cap == Q(1,19):
            require(0 < a < 1, 'two active budgets')
        if cap == Q(1,24):
            require(a == 0, 'label endpoint')
    print('PASS', counts, 'rank integrals,', cases, 'allocations and all price regimes')
    for rho,limit,cutoff in ((Q(1,2),793033514199,1284400991521),
                             (Q(1,3),768687206972,1337341288588)):
        l,u,g,h = limiting(rho)
        require(Q(limit,10**12) < l < u < Q(limit+1,10**12), 'asymptotic constant')
        require(Q(cutoff,10**12) < g < h < Q(cutoff+1,10**12), 'label cutoff')
        print('Limit L/D =',rho, 'ratio in',show(l,u),'cutoff in',show(g,h))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('K',type=int,nargs='?')
    parser.add_argument('L',type=int,nargs='?')
    parser.add_argument('b',type=Q,nargs='?')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if None in (args.K,args.L,args.b):
        parser.error('pass K L b, for example 16 8 1/16')
    try:
        K,L,b = args.K,args.L,args.b
        lo,hi,w,a = rates(K,L,b)
        unit = Q(4*(K-L)**2,K+L)
        print('Certified objective / (D*s_D^2)',show(lo/unit,hi/unit))
        print('Trial price',a)
        for m,(v,z) in sorted(w.items()):
            print('depth',m,'slates/score',show(v,v))
    except (ValueError,ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
