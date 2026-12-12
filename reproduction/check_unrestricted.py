"""A finite RMSE floor for arbitrary adaptive one-label rank designs.

Run python3 -B check_unrestricted.py for the lower bound alone or supply
tables/mixed/mixed_certificates.json to compare both budgets directly.
The price is paid entirely in scores. The bound also applies if labels
are capped at 300.
"""
import argparse
from fractions import Fraction as Q
import check_factor as normal
import check_price as price

require = normal.require
A = Q('4.74')
G = 4800
ALPHA = A*A/G
LIMIT = 300
# Right endpoints in units 2^-30, signed levels in units 10^-9.
RUNS = (
    (8830574, 764241585), (20156691, -764241585),
    (33183274, 385713005), (37895231, -227650239),
    (100989434, -764241585), (126924464, 242634597),
    (164772468, 764241585), (166676651, 297336323),
    (202431800, -764241585), (249646252, 590901250),
    (251876196, 764241585), (281470595, 173228791),
    (283791716, -764241585), (333856528, 6084340),
    (360975799, 764241585), (494748506, 659503711),
    (641609231, -764241585), (644192680, 654084685),
    (727627000, 764241585), (808343647, -764241585),
    (843847236, 720342876), (846005581, -764241585),
    (885540678, -673341223), (887540412, 764241585),
    (905152070, 275214599), (990448216, -764241585),
    (991852657, 440017567), (1049069600, 764241585),
    (1054990895, -190079691), (1055675057, -764241585),
    (1065837818, 502639830), (1066281990, 764241585),
    (1069704305, 116916876), (1070020480, -764241585),
    (1073095139, 36088057), (1073741824, 764241585),
)


def profile():
    require(price.GRID == 2**30 and price.UNIT == 10**11, "step units")
    runs = [[k, 100*v] for k,v in RUNS]
    power, den, peak = price.endpoint_powers(runs, LIMIT-1)
    contrast = Q(power[16] - power[8], 2*den)
    require(contrast > 0, "sign of contrast")
    totals = [0]*LIMIT
    visits = [0]*LIMIT
    for d,j,m in price.beta_moments(power,LIMIT):
        visits[d] += 1
        totals[d] += m
        # I(|E h|) <= d*ALPHA. Direct cross multiplication.
        require(m*m*(ALPHA.denominator+d*ALPHA.numerator)
                <= den*den*d*ALPHA.numerator, f"rank price {d} {j}")
    for d in range(1,LIMIT):
        require(visits[d] == d and totals[d] == d*power[1], "rank coverage")
    require(peak < price.UNIT and Q(peak**2, price.UNIT**2-peak**2) <= LIMIT*ALPHA,
            "tail price")
    return contrast


def gaussian():
    # Use the same strip estimate and dyadic kernel bounds as check_factor.
    normal.constants()
    scale, _ = normal.normalizer()
    atoms = (-20, -12, -5, 0, 5, 12, 20)
    prior = (89,165,182,128,182,165,89)
    require(sum(prior)==1000 and min(prior)>0 and max(map(abs,atoms))==20, "prior")
    cols = [normal.density(A*j/20) for j in atoms]
    value = 0
    for weights in zip(*cols,strict=True):
        a = b = c = 0
        for t,p,(lo,_) in zip(atoms,prior,weights,strict=True):
            w = p*lo
            a += w
            b += w*t
            c += w*t*t
        if a:
            require(a*c >= b*b, "quadratic loss")
            value += (a*c-b*b)//(a*20**2*1000)
    return value*scale-normal.ERROR


def check(certificate=None):
    contrast = profile()
    risk = gaussian()
    require(contrast > Q('0.09192385'), "step profile contrast")
    require(risk > Q('0.03773681'), "Gaussian Bayes risk")
    bound = contrast**2*risk
    floor = Q('0.0178570')
    require(bound > floor**2, "adaptive lower bound")
    print("Checked 44850 rank prices and depths >= 300 via the sup norm")
    print("Half contrast > 0.09192385 and Gaussian Bayes risk > 0.03773681")
    print("Adaptive mixed-depth RMSE at least",price.display(bound),"pp")
    if certificate is not None:
        require((price.G, price.K, price.L) == (G, 16, 8), "contrast or budget")
        reports = price.verify(price.read_json(certificate))
        require(set(reports) == {G, 300}, "both label caps")
        schedule = ((7, 19), (13, 94), (23, 26), (27, 73), (28, 22),
                    (44, 1), (48, 3), (72, 1))
        for cap, report in reports.items():
            require(report.schedule == schedule and report.used == G and
                    report.labels == 239, "eight-depth schedule")
            require(report.upper_sq <= Q('0.0191961')**2, "reported ceiling")
            require(report.upper_sq < Q(43, 40)**2 * bound, "adaptive comparison")
            require(report.upper_sq < Q('1.0043')**2 * report.lower_sq,
                    "affine comparison")
            print(f"PASS cap {cap}, RMSE within 7.5% of adaptive minimax "
                  "and 0.43% of affine minimax")
    return bound


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', nargs='?', help='mixed-depth certificate JSON')
    check(parser.parse_args().certificate)
