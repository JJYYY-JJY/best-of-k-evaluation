"""A lower bound for direction tests that randomize ONE common depth.

Use python3 -B check_direction.py [--verbose] with Python 3.11 or later.
Only integers and fractions enter the proof. No inputs are required.
One question, uniform percentiles, 4,800 candidates, one rank query per
independent slate, no label cap. A label closes its slate. The same prior
works at all depths. See the paper for the ternary simulation argument.
"""
import argparse
from fractions import Fraction as Q
from math import ceil, comb

G, D, TAIL, B = 4800, 10_000, 85, 1000
ENDPOINTS = (0, 700, 800, 850, 940, 998, 1000)
LEVELS = (-100, -168, 29, -211, 210, -42)
LIM = 3000
MASS = tuple((LIM*LIM-i*i)**11 for i in range(LIM+1))
NORM = 2*sum(MASS)-MASS[0]


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def target():
    """Integral of g times the signed step h, divided by two."""
    require(ENDPOINTS[0] == 0 and ENDPOINTS[-1] == B, 'support')
    require(max(map(abs, LEVELS))*D + LIM*B < B*D, 'invalid sign mean')
    require(NORM > 0 and all(w > 0 for w in MASS[:-1]) and MASS[-1] == 0, 'prior')
    # Log concavity makes the threshold below move in just one direction.
    require(all(MASS[i]**2 >= MASS[i-1]*MASS[i+1]
                for i in range(1, LIM)), 'log concavity on the positive half')
    require(MASS[0] >= MASS[1], 'log concavity at zero')
    value = Q(0)
    for l, r, h in zip(ENDPOINTS[:-1], ENDPOINTS[1:], LEVELS, strict=True):
        require(0 <= l < r <= B, 'partition')
        value += Q(h, 2*B)*(Q(r,B)**16-Q(l,B)**16-Q(r,B)**8+Q(l,B)**8)
    require(Q('0.03624499') < value < Q('0.036245'), 'separation')
    return value


def moments(d):
    """All E[h(U_(j))] at depth d, or the pointwise envelope at the tail."""
    if d == TAIL:
        return [Q(min(LEVELS), B), Q(max(LEVELS), B)]
    # h is a sum of signed threshold functions 1{U <= t}.
    out = [0]*d
    for end, a, b in zip(ENDPOINTS[1:], LEVELS, LEVELS[1:]+(0,), strict=True):
        s = 0
        for j in range(d, 0, -1):
            s += comb(d,j)*end**j*(B-end)**(d-j)
            out[j-1] += (a-b)*s
        require(s+(B-end)**d == B**d, 'binomial mass')
    vals = [Q(v, B**(d+1)) for v in out]
    avg = Q(sum((r-l)*z for l,r,z in zip(ENDPOINTS[:-1],ENDPOINTS[1:],LEVELS,
                                          strict=True)), B**2)
    require(sum(vals) == d*avg, 'rank mean identity')
    return vals


def envelope(d):
    vals = moments(d)
    c = round(D*(max(vals)+min(vals))/2)
    r = ceil(max(abs(D*v-c) for v in vals))
    require(all(abs(D*v-c) <= r for v in vals), 'rank range')
    return c, r


def half(n, a, b, c, last):
    """First coefficients of (a+b*z+c*z^2)^n via logarithmic differentiation."""
    row = [a**n]
    prev = 0
    for i in range(last):
        p = (n-i)*b*row[-1]+(2*n+1-i)*c*prev
        t, rem = divmod(p, (i+1)*a)
        require(rem == 0 and t > 0, 'coefficient recurrence')
        prev = row[-1]
        row.append(t)
    return row


def law(n, r, y):
    """Exact positive-hypothesis masses for the sum plus n, times (2D)^n."""
    a, b, c = D-y-r, 2*y, D-y+r
    require(0 < a <= c and 0 < b and a+b+c == 2*D, 'invalid channel')
    f = half(n,a,b,c,n)+half(n,c,b,a,n-1)[::-1]
    require(len(f) == 2*n+1 and sum(f) == (2*D)**n, 'ternary mass')
    return f


def bayes(d):
    n = G//d
    center, r = envelope(d)
    s = abs(center)
    require(s < LIM, 'no overlap')
    # Revealed x is an integer in units 1/D. Erase with probability y/D.
    # The strictly larger next multiple also handles x=0.
    step = LIM if d == 1 else 500 if d < 10 else 50
    denom = (2*D)**n
    total = 0
    for start in range(0, LIM-s, step):
        y = start+step
        f = law(n, r, y)
        left, right, k = 0, denom, 0
        for x in range(start, min(y, LIM-s)):
            # Conditional on x, the opposite law is the reversed f.
            # The two prior weights can be exchanged by reversing the sum.
            u, v = MASS[x+s], MASS[abs(x-s)]
            # f[k]/f[2*n-k] = ((D-y+r)/(D-y-r))^(k-n) is nondecreasing.
            # v/u is nondecreasing on x >= 0. Sweep the crossing once.
            while k <= 2*n and u*f[k] <= v*f[2*n-k]:
                left += f[k]
                right -= f[2*n-k]
                k += 1
            require(k == 0 or u*f[k-1] <= v*f[2*n-k+1], 'threshold drift')
            require(right >= 0, 'negative tail')
            total += (1 if x == 0 else 2)*(u*left+v*right)
    return Q(total, 2*NORM*denom)


def tests():
    # Named strings, grouped by their final sum, check the recurrence.
    from itertools import product
    for n in range(1,7):
        for r, y in ((0,3000),(1200,200),(111,500)):
            ref = [0]*(2*n+1)
            for seq in product((-1,0,1),repeat=n):
                v = 1
                for z in seq:
                    v *= D-y+z*r if z else 2*y
                ref[n+sum(seq)] += v
            require(ref == law(n,r,y), 'independent direct polynomial')
    require(moments(1)[0] == sum(moments(2))/2, 'first ranks')
    print('PASS direct ternary enumeration and depth-one rank')


def down(x):
    return '0.'+str(x.numerator*10**12//x.denominator).zfill(12)


def check(verbose=False):
    effect = target()
    print('Absolute contrast in accuracy units exceeds', down(effect))
    errors = {}
    for d in range(1, TAIL+1):
        err = bayes(d)
        require(Q('0.050206') < err <= Q(1,2), f'error bound failed at depth {d}')
        errors[d] = err
        if verbose:
            c, r = envelope(d)
            print(d, G//d, c, r, down(err))
    d = min(errors, key=errors.get)
    require(d == 32, 'location of smallest bound')
    print('Smallest Bayes error bound at depth', d, 'at least', down(errors[d]))
    print('Depths', TAIL, 'and above at least', down(errors[TAIL]))
    print('PASS error above 5% at 3.624 pp for a common depth randomized once')
    return effect, errors


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()
    if args.self_test:
        tests()
    else:
        check(args.verbose)
