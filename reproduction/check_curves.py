#!/usr/bin/env python3
"""Audit the 119 depth-eight curve certificates, using only the standard library.

    python3 check_curves.py inputs/point/curve_certificates.json
    python3 check_curves.py inputs/point/curve_certificates.json --csv pointwise.csv

This checks the implications of the supplied exact accuracies. It does not
reconstruct those accuracies from the underlying candidate archives. All
mathematical checks use integers or fractions; CSV comparison alone rounds
to the producer's binary64 format. No files are written.

For v=A or v=1-A, write R(z)=exp(-sum v[k] z^k/k) through order 8.
The [4/4] numerator and denominator of R are computed independently as
denominators of 1/R and R, respectively, via signed 4-by-4 minors. Alternating
descending roots of the reversed polynomials encode an indicator of four
intervals. Exact Newton sums give all longer accuracies without root rounding.
For k>8, interpolation of k*u**(k-1) at the eight switches has an error
with the sign of their monic product. Thus the indicator where the product
is negative minimizes A_k under the eight moment constraints. Applying this
to 1-A and complementing provides the upper endpoint.
"""
import argparse
import csv
import json
import math
import statistics
import sys
from fractions import Fraction as F
from itertools import permutations

DEPTH = 8
TARGETS = (12, 16, 32, 64)
BITS = 64
SCALE = 1 << BITS
KEYS = ("domain", "panel", "scorer")
FIELDS = ("A8", "truth", "lo", "hi", "identified", "width", "max_width",
          "relative", "certified_error", "fractional")


def require(condition, message):
    # Do not lose verification under python -O.
    if not condition:
        raise ValueError(message)


def unique_dict(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, f"duplicate JSON field {k!r}")
        out[k] = v
    return out


def probability(s):
    require(isinstance(s, str), "expected an exact rational string")
    value = F(s)
    require(0 <= value <= 1, "accuracy outside [0,1]")
    return value


def series(values, direction):
    """Multiply truncated exponential series, one factor exp(c*z**k) per k."""
    coeff = [F(1)] + [F(0)] * DEPTH
    for k, moment in enumerate(values, 1):
        previous = coeff.copy()
        term = F(1)
        for r in range(1, DEPTH // k + 1):
            term *= direction * moment / (k * r)
            for j in range(DEPTH - k*r + 1):
                coeff[j + k*r] += term * previous[j]
    return coeff


def det4(a):
    total = 0
    for p in permutations(range(4)):
        odd = sum(p[i] > p[j] for i in range(4) for j in range(i+1, 4)) % 2
        total += (-1 if odd else 1) * math.prod(a[i][p[i]] for i in range(4))
    return total


def denominator(seq):
    """Primitive integer coefficients q_i with [z^5..z^8] q * seq = 0."""
    matrix = []
    for k in range(5, 9):
        row = [seq[k-j] for j in range(5)]
        scale = math.lcm(*(x.denominator for x in row))
        matrix.append([x.numerator * (scale // x.denominator) for x in row])
    cofactors = [(-1)**j * det4([r[:j] + r[j+1:] for r in matrix])
                 for j in range(5)]
    require(cofactors[0] != 0, "defective Padé system (expected interior data)")
    common = math.gcd(*cofactors) * (1 if cofactors[0] > 0 else -1)
    return tuple(c // common for c in cofactors)


def approximant(v):
    neg = series(v, -1)
    pos = series(v, 1)
    num, den = denominator(pos), denominator(neg)
    # Both normalized series identities, including orders zero through four.
    for seq, lhs, rhs in ((neg, den, num), (pos, num, den)):
        for k in range(9):
            coefficient = sum(lhs[i]*seq[k-i] for i in range(min(k, 4)+1))
            expected = rhs[k] if k <= 4 else 0
            require(coefficient*rhs[0] == expected*lhs[0],
                    f"Padé identity failed at order {k}")
    return num, den


def check_roots(polys, brackets):
    """Verify strict isolation and parity of each of the 8 switches.

    Four disjoint sign changes or exact roots exhaust each degree-four
    polynomial, ruling out any hidden switches or higher multiplicities.
    """
    require(isinstance(brackets, list) and len(brackets) == 8,
            "expected eight switches")
    prev = SCALE
    for i, pair in enumerate(brackets):
        require(isinstance(pair, list) and len(pair) == 2 and
                all(type(x) is int for x in pair), f"bad switch {i+1}")
        lo, hi = pair
        require(0 < lo <= hi < prev and hi - lo <= 1,
                f"switch {i+1} must be interior, ordered, disjoint and one ulp or less")
        prev = lo
        poly = polys[i % 2]
        # q_0 + ... + q_4 z^4 becomes q_0 t^4 + ... + q_4.
        # The leading coefficient is positive. Its sign to the right
        # of the j-th largest root is (-1)**(j-1).
        orient = (-1)**(i // 2)

        def signed(x):
            return orient * sum(c * x**(4-j) * SCALE**j for j, c in enumerate(poly))

        if lo == hi:
            require(signed(lo) == 0, f"switch {i+1} claims a false exact root")
        else:
            require(signed(lo) < 0 < signed(hi), f"wrong signs at switch {i+1}")


def root_sums(poly):
    """Compute power sums after scaling each root by the leading coefficient.

    The scaled polynomial is monic over the integers, so Newton's recursion
    needs no rational arithmetic until the final rescaling.
    """
    lead = poly[0]
    c = [1] + [poly[j]*lead**(j-1) for j in range(1, 5)]
    sums = [4]
    result = {}
    for k in range(1, max(TARGETS)+1):
        value = -sum(c[j]*sums[k-j] for j in range(1, min(4, k-1)+1))
        if k <= 4:
            value -= k*c[k]
        sums.append(value)
        if k <= DEPTH or k in TARGETS:
            result[k] = F(value, lead**k)
    return result


def endpoint(short, brackets, upper):
    v = [1-x if upper else x for x in short]
    polys = approximant(v)
    check_roots(polys, brackets)
    starts, stops = map(root_sums, polys)
    results = {}
    for k in starts:
        exact = starts[k] - stops[k]
        # Independently enclose the integral over the four on-intervals.
        low = high = 0
        for i in range(0, 8, 2):
            x0, x1 = brackets[i]
            y0, y1 = brackets[i+1]
            low += x0**k - y1**k
            high += x1**k - y0**k
        unit = SCALE**k
        if upper:
            exact = 1 - exact
            low, high = unit - high, unit - low
        left, right = F(low, unit), F(high, unit)
        require(0 <= left <= exact <= right <= 1, f"root-sum enclosure failed at k={k}")
        require(right-left <= F(8*k, SCALE), f"excessive bracket width at k={k}")
        if k <= DEPTH:
            require(exact == short[k-1], f"incorrect short moment k={k}")
        else:
            results[k] = (left, exact, right)
    return results


def sign(x):
    return (x > 0) - (x < 0)


def check_cell(cell):
    data, switches, targets = cell["A"], cell["switches"], cell["targets"]
    require(isinstance(data, list) and len(data) == 8, "expected A_1 through A_8")
    require(isinstance(switches, list) and len(switches) == 2, "expected two profiles")
    require(isinstance(targets, dict) and set(targets) == set(map(str, TARGETS)),
            "expected exactly K=12,16,32,64")
    short = list(map(probability, data))
    base = short[-1]
    endpoints = []
    for up, roots in enumerate(switches):
        try:
            endpoints.append(endpoint(short, roots, bool(up)))
        except ValueError as exc:
            raise ValueError(f"{'upper' if up else 'lower'}: {exc}") from exc

    for k in TARGETS:
        truth = probability(targets[str(k)])
        a, lo, b = endpoints[0][k]
        c, hi, d = endpoints[1][k]
        # Positive Fourier representation of the worst-case mean-only width.
        worst = F(36 * sum(math.comb(2*k, k-j) for j in range(9, k+1, 18)), 4**k)
        require(b < truth < c, f"K={k}: supplied truth not strictly between brackets")
        require(0 < hi-lo <= worst, f"K={k}: exact interval exceeds worst-case width")
        require(not (a <= base <= b or c <= base <= d),
                f"K={k}: switch brackets fail to separate endpoints from A8")
        # Zero denotes ambiguity, including a true contrast of zero. A tie
        # in the actual contrast is neither a positive nor a negative case.
        identified = 1 if lo > base else (-1 if hi < base else 0)
        by_bounds = 1 if a > base else (-1 if d < base else 0)
        require(identified == by_bounds and identified in (0, sign(truth-base)),
                f"K={k}: inconsistent sign")
        # Reproduce exported columns from OUTER bounds, not root-sum centers.
        yield k, dict(A8=base, truth=truth-base, lo=a-base, hi=d-base,
                      identified=identified, width=d-a, max_width=worst,
                      relative=(d-a)/worst, certified_error=max(b-a, d-c),
                      fractional=(truth-a)/(d-a), exact_width=hi-lo)


def verify(doc):
    require(type(doc) is dict and type(doc["bits"]) is int and doc["bits"] == BITS,
            "expected 64-bit dyadic brackets")
    require(isinstance(doc["cells"], list) and len(doc["cells"]) == 119,
            "expected 119 cells")
    rows = {}
    for cell in doc["cells"]:
        key = tuple(cell[k] for k in KEYS)
        require(all(isinstance(s, str) and s for s in key) and key[0] in ("choice", "code"),
                f"bad cell key {key!r}")
        try:
            for k, row in check_cell(cell):
                require(key+(k,) not in rows, f"duplicate cell {key!r}")
                rows[key+(k,)] = row
        except (KeyError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
    require(len(rows) == 476, "expected 476 cell-budget intervals")
    return rows


def compare_csv(rows, stream):
    reader = csv.DictReader(stream)
    names = (*KEYS, "K", *FIELDS)
    require(reader.fieldnames is not None and sorted(reader.fieldnames) == sorted(names),
            "wrong or duplicate pointwise.csv fields")
    seen = set()
    for entry in reader:
        require(None not in entry and None not in entry.values(), "ragged CSV row")
        key = tuple(entry[k] for k in KEYS) + (int(entry["K"]),)
        require(key in rows and key not in seen, f"unexpected or duplicate CSV row {key}")
        seen.add(key)
        for name in FIELDS:
            ref = rows[key][name]
            if name == "identified":
                same = int(entry[name]) == ref
            else:
                # The producer writes Python float() values through DictWriter.
                same = float(entry[name]) == float(ref)
            require(same, f"{key}: CSV mismatch in {name}")
    require(len(seen) == len(rows), f"CSV covers {len(seen)} of {len(rows)} rows")


def report(rows):
    print("domain    K    N   pos   neg   tie    up  down   amb   median_width"
          "   worst_width    med_rel    max_error")
    for domain in ("choice", "code", "all"):
        for k in TARGETS:
            group = [r for key, r in rows.items()
                     if key[3] == k and (domain == "all" or key[0] == domain)]
            if not group:
                continue
            counts = [sum(sign(r["truth"]) == s for r in group) for s in (1, -1, 0)]
            counts += [sum(r["identified"] == s for r in group) for s in (1, -1, 0)]
            median = statistics.median(r["width"] for r in group)
            relative = statistics.median(r["relative"] for r in group)
            error = max(r["certified_error"] for r in group)
            print(f"{domain:7} {k:3} {len(group):4}" + "".join(f"{x:6}" for x in counts)
                  + f" {float(median):14.10f} {float(group[0]['max_width']):13.10f}"
                  + f" {float(relative):10.6f} {float(error):12.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("json", help="curve_certificates.json")
    parser.add_argument("--csv", help="optional frozen pointwise.csv")
    args = parser.parse_args()
    with open(args.json, encoding="utf-8") as stream:
        rows = verify(json.load(stream, object_pairs_hook=unique_dict))
    if args.csv:
        with open(args.csv, newline="", encoding="utf-8-sig") as stream:
            compare_csv(rows, stream)
    report(rows)
    print("PASS: 119 cells, 1904 switches, 476 intervals (952 endpoints), 476 signs"
          + (", all CSV columns" if args.csv else ""))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError) as exc:
        sys.exit(f"FAIL: {exc}")
