"""Decision risks and fixed-sample sign testing from integrated pair moments."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb
import numpy as np
from scipy.stats import binom


@lru_cache(None)
def critical(h):
    """Largest lower critical count for each discordance count, 2.5% inclusive."""
    cut = np.full(h+1, -1, int)
    for count in range(1, h+1):
        mass = 0
        for k in range(count//2+1):
            mass += comb(count, k)
            if 40*mass > (1 << count):
                break
            cut[count] = k
    return cut


def sign_power(n, h, r, v, C, delta):
    """Unconditional rejection probabilities of the two-sided 5% exact test."""
    if r == 0 or v == 0:
        return 0., 0.
    # Number of labeled unequal-score pairs is min(N,h).
    cap = min(n,h)
    j = np.arange(cap+1)
    counts = binom.pmf(j, n, r)
    counts[-1] = binom.sf(cap-1, n, r)
    p = float(v/(C*C*r))
    q = float((1+delta*C/v)/2)
    assert -1.e-10 <= min(p, q) and max(p, q) <= 1+1.e-10
    p, q = np.clip([p,q], 0., 1.)
    # Conditional on counts, each purchased comparison is discordant with
    # probability p. Conditional on discordance, probability of positive is q.
    discord = counts@binom.pmf(j[None, :], j[:, None], p)
    assert np.isclose(discord.sum(), 1., atol=1e-11, rtol=0)
    lo = critical(cap)
    up = discord@binom.cdf(lo, j, 1-q)
    down = discord@binom.cdf(lo, j, q)
    assert min(up, down) >= -1e-12 and up+down <= 1+1e-11
    if delta >= 0:
        assert down <= .025+1e-10
    if delta <= 0:
        assert up <= .025+1e-10
    return float(up), float(down)


def decision(m, G=4800, h=150, threshold=F(1, 200)):
    """Compute chance of increasing, and regret E[max(Delta-t,0)-I*(Delta-t)].

    Fair tie at the prespecified threshold. For d in [K,K+L] the contrast
    mass is rational. No normal approximations, no data-dependent cutoff.
    """
    if not isinstance(threshold,F) or threshold < 0:
        raise ValueError('Supply a nonnegative Fraction')
    d, c, delta, r, v = (m[x] for x in ('d','c','delta','r','v'))
    assert G % d == 0 and h >= 1 and 0 <= r <= 1
    n = G//d
    C = F(float(c)).limit_denominator(10**6)
    assert abs(float(C)-c) < 1e-14
    j = np.arange(n+1)
    pmf = binom.pmf(j, n, r)
    if r:
        probabilities = np.array([v/c**2-delta/c, 2*r-2*v/c**2, v/c**2+delta/c])/(2*r)
        assert probabilities.min() > -1e-10 and abs(sum(probabilities)-1) < 1e-11
        probabilities = np.maximum(probabilities,0.)
        probabilities /= probabilities.sum()
    else:
        probabilities = np.array([0.,1.,0.])
    mass = np.array([1.])
    prob = np.empty(n+1)
    prob[0] = .5 if threshold == 0 else 0.
    for t in range(1,n+1):
        paid = min(t,h)
        if t <= h:
            mass = np.convolve(mass, probabilities)
        # P[(t/n)*(C/paid)*S > threshold] + half equality.
        value = threshold*n*paid/(C*t)
        k, rem = divmod(value.numerator, value.denominator)
        index = k+paid
        if index >= len(mass):
            prob[t] = 0.
        else:
            prob[t] = mass[index+1:].sum()+(.5*mass[index] if not rem else 0.)
    inc = float(pmf@prob)
    excess = delta-float(threshold)
    always = max(-excess,0.)
    never = max(excess,0.)
    return dict(prob_inc=inc, loss=inc*always+(1-inc)*never, always=always, never=never)


def analyze(m, G=4800, h=150):
    z = decision(m, G, h, F(0))
    t = decision(m, G, h, F(1, 200))
    up, down = sign_power(G//m['d'], h, m['r'], m['v'], m['c'], m['delta'])
    return dict(**{'zero_'+k:v for k,v in z.items()}, **{'cost_'+k:v for k,v in t.items()},
                certify_inc=up, certify_dec=down, abstain=1-up-down)


if __name__ == '__main__':
    # One unequal-score pair, never tied. A fair-coin null and two deterministic
    # alternatives test orientation and the exact count threshold for rejection.
    assert critical(5)[5] == -1 and critical(6)[6] == 0
    for p, q in ((.25,.25), (1.,0.), (0.,1.), (.4,.1)):
        m = dict(d=2,c=.5,r=1.,delta=.5*(p-q),v=.25*(p+q))
        z = decision(m, G=2, h=1, threshold=F(0))
        assert abs(z['prob_inc']-(p+.5*(1-p-q))) < 1.e-12
        a = analyze(m, G=12, h=6)
        assert abs(a['certify_inc']-p**6) < 1.e-12 and abs(a['certify_dec']-q**6) < 1.e-12
    print('Exact sign and loss checks passed')
