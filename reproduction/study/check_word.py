#!/usr/bin/env python3
"""Independent pooled eight-label witness checker. Python 3.10+, stdlib only.

Run: python3 check_word.py witness.json [--words]  or  python3 check_word.py --self-test
Input: {"y":[...],"ends":[...],"plan":{"denominator":...,"components":[...],"basis":[...]}}.
Each of 646 questions has 100 equiprobable positions in increasing score order.
Draw with replacement and randomize tied positions independently of their labels.
The alternative chooses one variant BEFORE drawing a slate. Only the ranked
label string is observed, with question and variant hidden. This verifies
the supplied numerical model, not its source, provenance or generalization.
"""
import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction as F
from operator import mul

Q, H, DEPTH, DEN = 646, 100, 8, 1 << 50
WORDS = range(1 << DEPTH)
CLASSES = [[w for w in WORDS if w.bit_count() == k] for k in range(DEPTH+1)]
# Omit the smallest word of each weight, recovering it by normalization.
OMIT = {group[0] for group in CLASSES}
KEEP = [w for w in WORDS if w not in OMIT]
LANE = (H**DEPTH).bit_length()
MASK = (1 << LANE) - 1
CHOOSE = [[math.comb(k, j) for j in range(k+1)] for k in range(DEPTH+1)]
dot = getattr(math, "sumprod", lambda a, b: sum(map(mul, a, b)))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def binary(s):
    return type(s) is str and len(s) == H and not set(s).difference("01")


def groups(y, ends):
    """(zero, one) counts in ascending score groups."""
    lo = 0
    out = []
    for hi, flag in enumerate(ends, 1):
        if flag == "1":
            ones = y.count("1", lo, hi)
            out.append((hi-lo-ones, ones))
            lo = hi
    return out


def word_counts(blocks):
    """Integer generating polynomial at radix 2**LANE. Word 00000001
    has the winning label one. Each lane is <= 100**8, so no carries.

    Process groups from high to low. Of k iid draws, choose the r positions
    from this lower group in C(k,r) ways. Prepend their ordered iid letters
    to the old length-(k-r) word. Within a group every letter independently
    has multiplicity 'zeros' or 'ones', since the tie order is exchangeable.
    """
    dp = [1] + [0]*DEPTH
    for zeros, ones in reversed(blocks):
        size = zeros + ones
        powers = [size**j for j in range(DEPTH+1)]
        for k in range(DEPTH, 0, -1):
            acc = dp[k]
            for r in range(1, k+1):
                piece = dp[k-r] * CHOOSE[k][r]
                shift = LANE << (k-r)
                if not zeros or not ones:
                    # Exactly one possible prefix, made of r identical bits.
                    piece *= powers[r]
                    if ones:
                        piece <<= shift*((1 << r)-1)
                else:
                    for _ in range(r):
                        piece = zeros*piece + ((ones*piece) << shift)
                        shift *= 2
                acc += piece
            dp[k] = acc
    return [(dp[DEPTH] >> (w*LANE)) & MASK for w in WORDS]


def winner(blocks, k):
    """Numerator over H**k. (hi**k-lo**k)/(hi-lo) is an integer."""
    lo = value = 0
    for zeros, ones in blocks:
        hi = lo + zeros + ones
        value += ones*((hi**k - lo**k)//(hi-lo))
        lo = hi
    return value


def evaluate(y, ends):
    blocks = groups(y, ends)
    counts = word_counts(blocks)
    total_ones = y.count("1")
    for k, group in enumerate(CLASSES):
        mass = math.comb(8,k)*total_ones**k*(H-total_ones)**(8-k)
        require(sum(counts[w] for w in group) == mass, "word class mass mismatch")
    require(sum(counts) == H**8 and min(counts) >= 0, "invalid word mass")
    require(sum(counts[1::2]) == winner(blocks, 8), "winner bit mismatch")
    a64 = winner(blocks, 64)
    require(0 <= a64 <= H**64, "invalid winner mass")
    return counts, a64


def inverse_candidate(columns, bits):
    """Propose integer R approximating 2**bits A^-1 by fixed-point elimination.

    Truncation and pivot choice need no error assumptions: the proposal is
    certified separately below by recomputing every entry of RA exactly.
    """
    n = len(columns)
    scale = 1 << bits
    rows = [[v*scale for v in row] + [scale*int(j == i) for j in range(n)]
            for i, row in enumerate(zip(*columns))]
    for k in range(n):
        p = max(range(k, n), key=lambda j: abs(rows[j][k]))
        rows[k], rows[p] = rows[p], rows[k]
        pivot = rows[k][k]
        require(pivot != 0, "singular basis or insufficient fixed-point precision")
        tail = [(v << bits)//pivot for v in rows[k][k+1:]]
        rows[k][k:] = [scale] + tail
        for i, row in enumerate(rows):
            factor = row[k]
            if i != k and factor:
                row[k] = 0
                row[k+1:] = [x - ((factor*t) >> bits) for x, t in zip(row[k+1:], tail)]
    return [row[n:] for row in rows]


def certify_inverse(columns, residual, bits=160):
    """Bound x in A x = -residual in integer weight units.

    If ||RA-SI||_inf < S/2, the square matrix A is invertible and
    ||x||_inf <= 2 ||R residual||_inf / S by the Neumann bound.
    """
    n = len(residual)
    require(n and len(columns) == n and all(len(c) == n for c in columns),
            "basis must be square")
    scale = 1 << bits
    R = inverse_candidate(columns, bits)
    norm = max(sum(abs(dot(row, col) - (scale if i == j else 0))
                   for j, col in enumerate(columns)) for i, row in enumerate(R))
    require(2*norm < scale, "failed inverse contraction bound")
    bound = max(abs(dot(row, residual)) for row in R)
    return F(2*bound, scale), norm, bound, scale


def unpack(data):
    require(type(data) is dict and set(data) == {"y", "ends", "plan"}, "invalid input keys")
    y, ends, plan = data["y"], data["ends"], data["plan"]
    require(type(y) is list and type(ends) is list and len(y) == len(ends) == Q,
            "expected exactly 646 rows")
    require(all(binary(a) and binary(b) and b[-1] == "1" for a,b in zip(y,ends)),
            "rows must be 100 binary characters, with a final end marker")
    require(type(plan) is dict and set(plan) == {"denominator", "basis", "components"},
            "invalid plan keys")
    require(type(plan["denominator"]) is int and plan["denominator"] == DEN,
            "denominator must be 2^50")
    basis, entries = plan["basis"], plan["components"]
    require(type(entries) is list and type(basis) is list and len(basis) == len(KEEP)
            and all(type(j) is int and 0 <= j < len(entries) for j in basis)
            and len(set(basis)) == len(KEEP), "need 247 distinct valid basis indices")
    totals = [0]*Q
    parts = []
    for t, part in enumerate(entries):
        require(type(part) is list and len(part) == 3, f"bad component {t}")
        i, amount, swaps = part
        require(type(i) is int and 0 <= i < Q and type(amount) is int and 0 < amount <= DEN,
                f"bad row or weight in component {t}")
        require(type(swaps) is list and len(swaps)%2 == 0 and
                all(type(j) is int and 0 <= j < H for j in swaps), f"bad swaps in component {t}")
        z = list(y[i])
        for a,b in zip(swaps[::2], swaps[1::2]):
            z[a], z[b] = z[b], z[a]
        require(z.count("1") == y[i].count("1"), "label count changed")
        parts.append((i, amount, "".join(z)))
        totals[i] += amount
        require(totals[i] <= DEN, f"uncorrected weights exceed one in question {i}")
    return y, ends, parts, basis, totals


def verify(data, include_words=False):
    y, ends, parts, basis, totals = unpack(data)
    original = [evaluate(a, b) for a,b in zip(y, ends)]
    pooled = list(map(sum, zip(*(p for p, _ in original))))
    den8, den64 = Q*H**8, Q*H**64
    require(sum(pooled) == den8, "reference does not normalize")
    a8 = F(sum(pooled[1::2]), den8)
    a64 = F(sum(t for _,t in original), den64)
    initial = a64-a8
    require(initial != 0, "zero reference change")

    residual = [0]*len(WORDS)
    shift64 = 0
    slots = {part: j for j, part in enumerate(basis)}
    columns = [None]*len(basis)
    per_row = [0]*Q
    for t, (i, amount, alt) in enumerate(parts):
        w, y64 = evaluate(alt, ends[i])
        v, base64 = original[i]
        diff = [x-y for x,y in zip(w,v)]
        # The identity holds separately in each column, so it survives
        # arbitrary real corrections. It recovers one omitted word per class.
        require(all(sum(diff[j] for j in cls) == 0 for cls in CLASSES),
                "a word-count dependency failed")
        residual = [x+amount*y for x,y in zip(residual, diff)]
        shift64 += amount*(y64-base64)
        if t in slots:
            columns[slots[t]] = [diff[j] for j in KEEP]
            per_row[i] += 1
    center_counts = [p*DEN+x for p,x in zip(pooled, residual)]
    require(min(center_counts) >= 0 and sum(center_counts) == DEN*den8,
            "uncorrected mixture does not normalize")
    require(all(sum(residual[j] for j in cls) == 0 for cls in CLASSES),
            "bad omitted-coordinate residual")
    radius, norm, bound, scale = certify_inverse(columns, [residual[j] for j in KEEP])

    # Each corrected variant spends probability formerly on its own reference
    # row. Rowwise nonnegative leftovers and positive components suffice.
    slack = min(F(DEN-totals[i]) - per_row[i]*radius for i in range(Q))
    smallest = min(amount - (radius if t in slots else 0)
                   for t, (_,amount,_) in enumerate(parts))
    require(smallest > 0, "correction may make a component nonpositive")
    require(slack >= 0, "correction may overspend a row's probability")
    # The exact solution to A x = -residual cancels all 247 kept words.
    # The nine independent class sums cancel the rest. A8 is therefore
    # exactly unchanged. Every variant-reference A64 difference is <=1.
    center = a64 + F(shift64, DEN*den64)
    error = len(basis)*radius/(Q*DEN)
    lower, upper = center-error-a8, center+error-a8
    opposite = -upper if initial > 0 else lower
    require(opposite > 0, "strict sign reversal is not certified")
    values = dict(a8_common=a8, a64_reference=a64, initial=initial,
                  a64_alternative_lower=center-error, a64_alternative_upper=center+error,
                  lower=lower, upper=upper, opposite=opposite,
                  smaller_sign_margin=min(abs(initial), opposite),
                  contraction=F(norm, scale), radius_weight_units=radius,
                  weight_radius=radius/DEN, accuracy_radius=error,
                  min_component_lower=smallest/DEN, min_reference_leftover_lower=slack/DEN)
    result = dict(certified=True, questions=Q, atoms_per_question=H,
                  variants=len(parts), participating_questions=sum(x>0 for x in totals),
                  denominator=DEN, basis_size=len(basis), omitted_words=sorted(OMIT),
                  matched_words=len(WORDS), pooled_denominator=den8,
                  implicit_correction=True, inverse_scale=scale,
                  scaled_defect_inf=norm, scaled_preconditioned_residual_inf=bound,
                  max_abs_uncorrected_residual=max(map(abs, residual)),
                  tv=0, minimax_error_lower="1/2",
                  exact={key:str(v) for key,v in values.items()},
                  display_rounded={key:format(float(v), ".15g") for key,v in values.items()})
    if include_words:
        result["pooled_counts"] = pooled
    return result


def self_test():
    """Small synthetic checks only. No files, corpus inputs or random draws."""
    from itertools import product

    # Four equally likely positions, middle two tied with opposite labels.
    # Stable sorting iid draws amounts to independent random tie priority.
    s, labels = (0,1,1,2), (1,0,1,0)
    expected = [0]*256
    for draws in product(range(4), repeat=8):
        w = 0
        for i in sorted(draws, key=s.__getitem__):
            w = 2*w + labels[i]
        expected[w] += 1
    require(word_counts([(0,1), (1,1), (1,0)]) == expected, "tie enumeration")
    y = "".join(str(v)*25 for v in labels)
    flags = "".join("1" if i in (25,75,100) else "0" for i in range(1,101))
    counts, a64 = evaluate(y, flags)
    require(counts == [c*25**8 for c in expected], "incorrect pooled scaling")
    require(2*a64 == 75**64 + 25**64, "bad tie winner")
    tied, tied64 = evaluate("0"*70+"1"*30, "0"*99+"1")
    require(all(tied[w] == 30**w.bit_count()*70**(8-w.bit_count()) for w in WORDS)
            and 10*tied64 == 3*H**64, "bad all-tied law")
    cols, res = [[3, 1], [2, 4]], [5, -7]
    radius, norm, _, scale = certify_inverse(cols, res)
    # A=[[3,2],[1,4]], A^-1 res=(34,-26)/10.
    require(F(34,10) <= radius < 7 and 2*norm < scale, "bad correction bound")
    # Negative pivot and row exchange. A*(2,-3,5) = (-13,-11,7).
    radius, _, _, _ = certify_inverse([[0,-4,1], [1,1,0], [-2,0,1]], [-13,-11,7])
    require(5 <= radius < 11, "bad pivoting")
    for bad in ([[1,2],[2,4]], [[1,0],[0,0]]):
        try:
            certify_inverse(bad, res)
        except ValueError:
            continue
        raise ValueError("singular basis accepted")
    for invalid in ('{"y":[],"ends":[],"plan":{}}', '{"plan":1,"plan":2}'):
        try:
            unpack(json.loads(invalid, object_pairs_hook=unique_keys))
        except ValueError:
            continue
        raise ValueError("malformed input accepted")
    print("PASS: mixed and full ties, 256 masses, winner, pivoting, singular and input rejection")


def unique_keys(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", help="witness JSON file")
    parser.add_argument("--words", action="store_true", help="include 256 common word numerators")
    parser.add_argument("--self-test", action="store_true", help="run only synthetic checks")
    args = parser.parse_args()
    if args.self_test:
        require(not args.input, "do not combine --self-test with a witness")
        return self_test()
    if not args.input:
        parser.error("provide a witness or --self-test")
    with open(args.input, "rb") as f:
        raw = f.read()
    result = verify(json.loads(raw, object_pairs_hook=unique_keys), args.words)
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ArithmeticError) as exc:
        print(f"NOT CERTIFIED: {exc}", file=sys.stderr)
        sys.exit(1)
