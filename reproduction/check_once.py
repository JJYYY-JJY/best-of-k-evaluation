#!/usr/bin/env python3
"""An exact weighted van Trees certificate for one prechosen common depth.

    python3 -B check_once.py
    python3 -B check_once.py --self-test

Python 3.11+ standard library. The public rational parameters are

    import runpy
    api = runpy.run_path("check_once.py")
    model = api["build"](T="477/500", rho="107/200", s="93/200",
                         r="3/2", s1=6, degree=8, u=0, v=0, w=0, z="-9/10")
    capped, uncapped = api["bounds"](model)

Each dictionary maps depths to rational Bayes MSE lower bounds for Delta.
Key 80 represents the entire tail. Both budgets check depths 1-79
directly. build() integrates once with q as a formal indeterminate. Only
univariate polynomial evaluation is needed for each certificate pair.

The target is A16-A8. A policy chooses one depth independently of the
data and sees ranks only, with at most one label per fresh iid slate.
For a uniform percentile U, the conditional mean of 2Y-1 is X above
T and B=-rho X+s Z below. Independent X,Z have densities proportional
to (1-X^2)^r and (1-Z^2)^s1 on [-1,1]. The top rank at depth d has
high-region probability q=1-T^d.
The same parameter prior applies at every depth. Weighted van Trees
allows the field to depend on that depth. Conditioning on the choice
and averaging Bayes risks therefore preserves the uniform lower bound,
including adaptive rank selection and arbitrary nonlinear estimators.
"""
import argparse
from fractions import Fraction as F
from math import comb, isqrt, lcm
from typing import NamedTuple


G, CAP, FIRST, TAIL = 4800, 300, 16, 80
TARGET = F("0.0206164")
LIMIT = F("109.127")
CEILINGS = (F("0.0205434"), F("0.0202516"), F("0.0191961"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rational(x):
    require(type(x) in (int, str, F), "use integers, rational strings or Fraction")
    return F(x)


# Sparse polynomials in (X,Z,q), with exact coefficients.
ONE = {(0, 0, 0): F(1)}
X = {(1, 0, 0): F(1)}
Z = {(0, 1, 0): F(1)}
Q = {(0, 0, 1): F(1)}


def scale(a, p):
    return {key: a*c for key, c in p.items()} if a else {}


def add(*parts):
    out = {}
    for p in parts:
        for key, a in p.items():
            out[key] = out.get(key, 0)+a
    return {key: a for key, a in out.items() if a}


def mul(*parts):
    out = ONE
    for p in parts:
        tmp = {}
        for (i, j, k), a in out.items():
            for (h, l, m), b in p.items():
                key = i+h, j+l, k+m
                tmp[key] = tmp.get(key, 0)+a*b
        out = {key: a for key, a in tmp.items() if a}
    return out


def diff(p, axis):
    out = {}
    for key, c in p.items():
        if key[axis]:
            powers = list(key)
            powers[axis] -= 1
            out[tuple(powers)] = c*key[axis]
    return out


def noise_polynomial(degree):
    """Return the polynomial P evaluated by composition.

    For y=x^2, P=(1-y)A(y). Check coefficientwise that A>=0 and
    1-(1-y)A^2>=0, proving 0<=P<=sqrt(1-y) on the full interval.
    """
    require(type(degree) is int and degree >= 2 and degree % 2 == 0,
            "degree is the even degree of P, at least 2")
    a = [F(comb(2*j, j), 4**j) for j in range(degree//2)]
    square = [F(0)]*(2*len(a)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(a):
            square[i+j] += x*y
    require(min(a) > 0 and square[0] == 1 and
            all(x >= y for x, y in zip(square, square[1:]+[0])),
            "noise polynomial dominance")

    def evaluate(p):
        y = mul(p, p)
        out = scale(a[-1], ONE)
        for c in reversed(a[:-1]):
            out = add(scale(c, ONE), mul(y, out))
        return mul(add(ONE, scale(-1, y)), out)
    return evaluate


def moments(p, degree):
    """Ordinary and reduced moments for density proportional to (1-x^2)^p.

    The reduced measure divides that density by (1-x^2)^2 without
    renormalizing. A beta-integral recurrence cancels both normalizing
    constants even for noninteger p. p>1 makes the reduced measure finite.
    """
    p = rational(p)
    require(p > 1, "both Jacobi exponents must exceed 1")
    ordinary = [F(0)]*(degree+1)
    reduced = [F(0)]*(degree+5)
    ordinary[0] = F(1)
    reduced[0] = (4*p*p-1)/(4*p*(p-1))
    for i in range(0, degree+3, 2):
        reduced[i+2] = reduced[i]*(i+1)/(i+2*p-1)
        if i+2 <= degree:
            ordinary[i+2] = ordinary[i]*(i+1)/(i+2*p+3)
    for i, a in enumerate(ordinary):
        require(reduced[i]-2*reduced[i+2]+reduced[i+4] == a,
                "inconsistent reduced beta moments")
    require(4*p*p*reduced[2] == p*(2*p+1)/(p-1), "scalar prior information")
    return ordinary, reduced


def integrate(p, mx, mz):
    """Integrate X,Z and retain polynomial coefficients in q."""
    terms = [F(0)]*(1+max((k for i, j, k in p), default=0))
    for (i, j, k), c in p.items():
        if not (i % 2 or j % 2):
            terms[k] += c*mx[i]*mz[j]
    return tuple(terms)


def square_integral(p, mx, mz):
    """Contract the square using integer arithmetic within each parity class."""
    den = lcm(*(a.denominator for a in p.values()))
    dx = lcm(*(a.denominator for a in mx))
    dz = lcm(*(a.denominator for a in mz))
    ax = [int(x*dx) for x in mx]
    az = [int(x*dz) for x in mz]
    buckets = [[] for _ in range(4)]
    out = [0]*(1+2*max((k for i, j, k in p), default=0))
    for (i, j, k), c in p.items():
        a = int(den*c)
        group = buckets[2*(i % 2)+j % 2]
        out[2*k] += a*a*ax[2*i]*az[2*j]
        for h, l, m, b in group:
            out[k+m] += 2*a*b*ax[i+h]*az[j+l]
        group.append((i, j, k, a))
    return tuple(F(x, den*den*dx*dz) for x in out)


def evaluate(poly, q):
    value = F(0)
    for a in reversed(poly):
        value = value*q+a
    return value


class Model(NamedTuple):
    T: F
    contrast: F
    mean: tuple
    prior: tuple
    weight2: F

    def pair(self, q, n):
        """Return M, total information upper bound J and Bayes MSE floor."""
        q = rational(q)
        require(0 < q <= 1 and type(n) is int and n > 0, "invalid q or n")
        m = evaluate(self.mean, q)
        prior = evaluate(self.prior, q)
        j = prior + n*q*q*self.weight2
        require(prior >= 0 and j > 0, "nonpositive information denominator")
        return m, j, (self.contrast*m)**2/j


def build(T="477/500", rho="107/200", s="93/200", r="3/2", s1=6,
          u=0, v=0, w=0, z="-9/10", degree=8, *, audit=False):
    """Construct the common prior and the polynomial certificate in q.

    r,s1 are the density exponents on X,Z. W=1+u X^2+v XZ+w Z^2+z X^4.
    The argument uses |W| for the Fisher inequality, so either sign is safe.
    """
    T, rho, s, r, s1, u, v, w, z = map(rational, (T, rho, s, r, s1, u, v, w, z))
    require(0 < T < 1 and s > 0 and abs(rho)+s <= 1, "infeasible two-region law")
    require(r > 1 and s1 > 1, "singular reduced prior")
    contrast = T**8*(1-T**8)
    require(contrast > 0, "zero target contrast")
    P = noise_polynomial(degree)
    x2, z2 = mul(X, X), mul(Z, Z)
    W = add(ONE, scale(u, x2), scale(v, mul(X, Z)), scale(w, z2), scale(z, mul(x2, x2)))
    B = add(scale(-rho, X), scale(s, Z))
    gap = add(X, scale(-1, B))
    C = add(B, mul(Q, gap))
    alpha = add(scale(1+rho, Q), scale(-rho, ONE))
    pb, pc = P(B), P(C)
    vx = mul(W, add(pc, mul(add(ONE, scale(-1, Q)), pb)))
    vz = scale(1/s, mul(W, add(scale(rho, pc), scale(-1, mul(alpha, pb)))))

    def directional(f):
        return add(mul(diff(f, 0), vx), mul(diff(f, 1), vz))

    # All three identities hold polynomially, including the tail q=1.
    # Delta = contrast*(X-B)/2 since a k-maximum is below T with chance T^k.
    signal = mul(W, add(pb, pc))
    require(directional(B) == scale(-1, mul(Q, W, pb)), "B derivative")
    require(directional(C) == mul(Q, W, pc), "C derivative")
    require(directional(gap) == signal, "target derivative")
    # Every rank has high-region probability in [0,q]. Its sign mean m
    # interpolates B,C. Concavity of sqrt(1-m^2) gives |D_V m| <=
    # q |W| sqrt(1-m^2). On the open square |B| <= |rho||X|+s|Z| < 1,
    # even when |rho|+s=1. Thus |m|<1 also at q=1. The boundary is null.
    # Conditional Bernoulli information is (D_V m)^2/(1-m^2), hence at
    # most q^2 W^2. Conditional score increments have zero mean, so the
    # information adds across adaptive choices and has no prior cross term.
    fx, fz = add(ONE, scale(-1, x2)), add(ONE, scale(-1, z2))
    R = mul(fx, fz)
    S = add(mul(R, add(diff(vx, 0), diff(vz, 1))),
            scale(-2*r, mul(X, fz, vx)), scale(-2*s1, mul(Z, fx, vz)))
    # S/R = div(pi V)/pi. The prior vanishes on the boundary and V is
    # bounded. The reduced moments below establish square integrability.
    limit = 2*(degree+7)
    require(all(2*(i+j) <= limit for i, j, k in S), "degree of squared score")
    ax, rx = moments(r, limit)
    az, rz = moments(s1, limit)
    mean = integrate(scale(F(1, 2), signal), ax, az)
    weight2, = integrate(mul(W, W), ax, az)
    require(weight2 > 0, "zero expected squared weight")
    prior = square_integral(S, rx, rz)
    # Independently check the integration by parts numerator and mean score.
    signed = mul(R, S)
    require(not any(integrate(signed, rx, rz)), "nonzero prior score mean")
    require(not any(integrate(add(mul(gap, signed), mul(R, R, signal)), rx, rz)),
            "weighted integration by parts")
    if audit:
        require((r, s1) == (F(3, 2), 6), "direct audit requires the published exponents")
        audit_polynomials(rx, rz, S, R, W, signal, mean, prior, weight2)
        # A second integration by parts gives E[(S/R)^2] = -E[D_V(S/R)].
        # The boundary term vanishes since both exponents exceed one.
        alt = add(mul(S, directional(R)), scale(-1, mul(R, directional(S))))
        require(integrate(alt, rx, rz) == prior, "prior score derivative audit")
    return Model(T, contrast, mean, prior, weight2)


def bounds(model):
    """Return direct bounds for both budgets, reusing identical pairs."""
    require(FIRST*CAP == G and G//TAIL == 60 <= CAP, "budget cutoffs")
    # For every d>=80, all rank means interpolate B and X and n<=60.
    # The single enlarged pair q=1, n=60 suffices for the entire tail.
    tail = model.pair(1, G//TAIL)[2]
    capped, uncapped = {TAIL: tail}, {TAIL: tail}
    for d in range(1, TAIL):
        q, n = 1-model.T**d, G//d
        require(0 < q < 1 and n*d <= G < (n+1)*d, "invalid depth budget")
        uncapped[d] = model.pair(q, n)[2]
        capped[d] = uncapped[d] if n <= CAP else model.pair(q, CAP)[2]
        require(capped[d] >= uncapped[d], "information increased under the cap")
    return capped, uncapped


def audit_polynomials(rx, rz, S, R, W, signal, mean, prior, weight2):
    """Check both reduced measures and expand the entire square independently."""
    # For r=3/2 the reduced X measure is 8/3 times the arcsine law.
    mx = [F(8*comb(i, i//2), 3*2**i) if i % 2 == 0 else F(0)
          for i in range(len(rx))]

    # Integrate z^j(1-z^2)^k by the binomial formula on [-1,1].
    def raw(j, k):
        if j % 2:
            return F(0)
        return sum(F(2*(-1)**i*comb(k, i), j+2*i+1) for i in range(k+1))

    norm = raw(0, 6)
    require(norm > 0, "invalid Z normalization")
    mz = [raw(j, 4)/norm for j in range(len(rz))]
    require(mx == rx and mz == rz, "independent moment audit")
    # This route uses ordinary polynomial multiplication, avoiding the
    # integer parity contraction. All identities hold coefficientwise in q.
    require(integrate(mul(S, S), mx, mz) == prior, "expanded prior information")
    require(integrate(mul(R, R, W, W), mx, mz) == (weight2,), "expanded weight")
    require(integrate(scale(F(1, 2), mul(R, R, signal)), mx, mz) == mean,
            "expanded target mean")


def decimal(integer, places=15):
    factor = 10**places
    return f"{integer//factor}.{integer%factor:0{places}d}"


def report(label, model, table):
    require(set(table) == set(range(1, TAIL+1)), "missing depth")
    # Compare both thresholds by cross multiplication without rounding.
    # MSE = contrast^2 M^2/J, so LIMIT*MSE > contrast^2 iff J/M^2 < LIMIT.
    for d, mse in table.items():
        require(mse > TARGET**2, f"{label}, depth {d}: RMSE threshold failed")
        require(LIMIT*mse > model.contrast**2, f"{label}, depth {d}: ratio limit failed")
    floor = min(table.values())
    winners = [d for d, mse in table.items() if mse == floor]
    require(winners == [25], f"{label}: unexpected limiting depths {winners}")
    ratio = model.contrast**2/floor
    scale = 10**15
    j = ratio.numerator*scale//ratio.denominator
    rmse = isqrt(floor.numerator*(100*scale)**2//floor.denominator)
    require(F(rmse, 100*scale)**2 <= floor < F(rmse+1, 100*scale)**2,
            "outward RMSE rounding")
    print(f"{label}: 79 individual depths + 80-4800, limiting depth 25")
    print(f"  max J/M^2 in [{decimal(j)}, {decimal(j+1)}) < 109.127")
    print(f"  common-depth minimax RMSE >= {decimal(rmse)} pp")
    return floor


def verify(model):
    """Verify the release constants for both budgets."""
    require((G, CAP, FIRST, TAIL) == (4800, 300, 16, 80), "unexpected budgets")
    require(0 < CEILINGS[2] < CEILINGS[1] < CEILINGS[0] < TARGET, "ceiling order")
    require(LIMIT > 0 and model.contrast**2 > TARGET**2*LIMIT, "coarse ratio bound")
    capped, uncapped = bounds(model)
    # Integration by parts gives E[(estimate-Delta)*joint score] =
    # contrast*M. The expected score square is at most J. Cauchy-Schwarz
    # gives the stated Bayes MSE floor, also conditional on the chosen depth.
    a = report("4800 scores, 300-label cap", model, capped)
    b = report("4800 scores, uncapped", model, uncapped)
    require(a == b, "inconsistent limiting pair")
    print("PASS both budgets: RMSE > 0.0206164 > 0.0205434 > 0.0202516 > 0.0191961")
    print("The three mixed-design ceilings are supplied comparison constants.")


def self_test():
    model = build(audit=True)
    # Direct endpoint derivatives are checked as polynomial identities by build().
    # Check truncation against the specified four-term P independently.
    expected = {(0, 0, 0): F(1), (2, 0, 0): F(-1, 2), (4, 0, 0): F(-1, 8),
                (6, 0, 0): F(-1, 16), (8, 0, 0): F(-5, 16)}
    require(noise_polynomial(8)(X) == expected, "degree-eight polynomial")
    require(model.weight2 == 1-F(9, 5)*F(1, 16)+F(81, 100)*F(7, 384),
            "X fourth and eighth moments")
    for kwargs in (dict(r=1), dict(s1=1), dict(s=0), dict(T=1),
                   dict(rho="108/200"), dict(degree=3)):
        try:
            build(**kwargs)
        except ValueError:
            continue
        raise ValueError(f"accepted invalid parameters {kwargs}")
    print("PASS independent moments, full polynomial square, score derivative and parameters")
    verify(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
        else:
            verify(build())
    except (ValueError, ArithmeticError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")
