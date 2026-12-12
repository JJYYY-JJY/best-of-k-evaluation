#!/usr/bin/env python3
"""Verify the two directional error bounds for the fixed w008 score test.

    python3 -B check_likelihood.py tables/likelihood/likelihood.json --root .
    python3 -B check_likelihood.py --self-test

Python 3.11 standard library only. A slate has a uniform observed question
and eight independent draws with replacement. One observes the score levels
and labels, without candidate IDs. The two numerical tables are specified.
A score-label pair possible under only one table decides without error.
Otherwise add the eight rounded log-ratios, then clip the running total.
At the end choose the first table above the threshold, the second below,
and randomize exactly as specified at equality.

Reconstruct both single-slate subdistributions from the compact GPQA arrays
and the disjoint swaps. Check the finite-state test, including all lost
rounding mass, with integers and fractions. This checks the given pair of
laws. It does not address unknown scorers, other alternatives, or selection.
"""
import argparse
import ast
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path
import re
import sys
from zipfile import ZipFile, BadZipFile


ROWS, POSITIONS, M, N = 646, 100, 8, 500
SCALE, CLIP, UNIT = 16, 256, 2**96
DEN = ROWS*POSITIONS**M
SCORER = "GPM_scores"
# Pin the semantic inputs only, allowing ZIP repacking and JSON reformatting.
LABEL_HASH = "1c6f1df87745aa0146dbbbbcb62c55e896b63b1ed4eeaf0ed505010d4109c15b"
SCORE_HASH = "3532062aec332d35673f1674021a460aa2b1b71456be32e6da1af0d81180945c"
PLAN_HASH = "b950166e1ca40226d98a0a99c5d2e5405c6b641d4100f62c34f219be7a3fb991"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = {}
    for k, v in pairs:
        require(k not in obj, f"duplicate JSON field {k!r}")
        obj[k] = v
    return obj


def read_json(path):
    with open(path, "rb") as src:
        data = src.read(1_000_001)
    require(len(data) <= 1_000_000, f"oversized file {path}")
    return json.loads(data, object_pairs_hook=unique)


def rational(obj, name):
    s = obj[name]
    require(type(s) is str and len(s) <= 2048 and
            re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", s),
            f"expected quoted rational for {name}")
    return Q(s)


def read_array(z, name, dtype, width, shape):
    """Read the release's fixed C-contiguous NPY format, never object data."""
    name += ".npy"
    require(z.namelist().count(name) == 1, f"missing or duplicate {name}")
    size = width*prod(shape)
    require(z.getinfo(name).file_size <= size+4096, f"oversized {name}")
    raw = z.read(name)
    require(raw[:8] == b"\x93NUMPY\x01\x00", f"expected compact NPY v1 for {name}")
    start = 10+int.from_bytes(raw[8:10], "little")
    require(len(raw) == start+size and raw[start-1] == 10, f"wrong size for {name}")
    header = ast.literal_eval(raw[10:start].decode("ascii").strip())
    require(header == dict(descr=dtype, fortran_order=False, shape=shape),
            f"unsupported layout for {name}")
    return raw[start:]


def inputs(root):
    with ZipFile(root/"inputs/weaver/GPQA_8B.npz") as z:
        labels = read_array(z, "y", "|u1", 1, (ROWS, POSITIONS))
        raw = read_array(z, "names", "<U25", 100, (19,))
        names = [raw[i:i+100].decode("utf-32-le").rstrip("\0")
                 for i in range(0, len(raw), 100)]
        require(names.count(SCORER) == 1, f"expected exactly one {SCORER}")
        scores = read_array(z, "scores", "|u1", 1, (19, ROWS, POSITIONS))
        start = names.index(SCORER)*len(labels)
        scores = scores[start:start+len(labels)]
    require(sha256(labels).hexdigest() == LABEL_HASH and max(labels) <= 1,
            "unexpected binary label array")
    require(sha256(scores).hexdigest() == SCORE_HASH, "unexpected compact score array")
    record = read_json(root/"inputs/identity/deterministic/w008.json")[str(N)]
    plan = record["plan"]
    require(type(plan) is list and
            sha256(json.dumps(plan, separators=(",", ":")).encode()).hexdigest() == PLAN_HASH,
            "unexpected w008 swap plan for 500 slates")
    moves = {}
    for r, indices in plan:
        require(type(r) is int and 0 <= r < ROWS and r not in moves,
                "invalid or duplicate swap row")
        require(type(indices) is list and indices and len(indices) % 2 == 0 and
                all(type(j) is int and 0 <= j < POSITIONS for j in indices) and
                len(indices) == len(set(indices)), f"invalid disjoint swaps in row {r}")
        moves[r] = indices
    return labels, scores, moves, record["bounds"]


@lru_cache(None)
def increment(a, b):
    """Nearest integer to 16 log2(a/b), by crossing exact half-step thresholds."""
    require(min(a, b) > 0, "exclusive observations must decide immediately")
    if a < b:
        return -increment(b, a)
    # At the k+1/2 boundary, (a/b)^32 = 2^(2k+1). Equality cannot
    # occur for positive integer a,b by the parity of the exponent of 2.
    value, boundary, k = a**(2*SCALE), 2*b**(2*SCALE), 0
    while value > boundary:
        boundary *= 4
        k += 1
    require(value != boundary, "unexpected likelihood rounding tie")
    return k


def winner_numerator(atoms, depth):
    """Uniform ties within a score level. The denominator is POSITIONS**depth."""
    left = result = 0
    for level in sorted({x for x, _ in atoms}):
        good = atoms[level, 1]
        right = left + good + atoms[level, 0]
        share, rem = divmod(right**depth-left**depth, right-left)
        require(rem == 0, "nonintegral winner mass")
        result += good*share
        left = right
    return result


def square(hist):
    """Square a sparse Laurent polynomial of integer counts."""
    out = Counter()
    terms = list(hist.items())
    for j, (x, a) in enumerate(terms):
        out[2*x] += a*a
        for y, b in terms[:j]:
            out[x+y] += 2*a*b
    return out


def slate_counts(first, second):
    """Eight draws on a common question. Exclusive events contribute no error."""
    common = first.keys() & second.keys()
    kernel = [(key, increment(first[key], second[key])) for key in common]
    for atoms in (first, second):
        single = Counter()
        for key, step in kernel:
            single[step] += atoms[key]
        slate = square(square(square(single)))
        require(M == 8 and sum(slate.values()) == sum(single.values())**M,
                "incorrect common-support slate mass")
        yield slate


def reconstruct(labels, scores, moves, bounds):
    # Apply the rank swaps to original candidate scores, keeping labels fixed.
    # Within equal scores, the swap positions use stable original index order.
    hist = [Counter(), Counter()]
    changes = [0, 0]
    for r in range(ROWS):
        start = r*POSITIONS
        y = labels[start:start+POSITIONS]
        s = scores[start:start+POSITIONS]
        first = Counter(zip(s, y))
        second = first
        if r in moves:
            order = sorted(range(POSITIONS), key=s.__getitem__)
            alt = bytearray(s)
            indices = moves[r]
            for i, j in zip(indices[::2], indices[1::2], strict=True):
                a, b = order[i], order[j]
                alt[a], alt[b] = alt[b], alt[a]
            second = Counter(zip(alt, y))
            require(first != second, f"unchanged score-label law for swap row {r}")
            for acc, law in zip(hist, slate_counts(first, second), strict=True):
                acc.update(law)
        else:
            for acc in hist:
                acc[0] += POSITIONS**M
        for i, atoms in enumerate((first, second)):
            changes[i] += (winner_numerator(atoms, 64)
                           - winner_numerator(atoms, 8)*POSITIONS**56)
    deltas = tuple(Q(v, ROWS*POSITIONS**64) for v in changes)
    require(deltas == (rational(bounds, "initial"), rational(bounds, "alternate")),
            "the reconstructed A64-A8 contrasts disagree with the identity witness")
    require(deltas[0]*deltas[1] < 0, "the two tables do not reverse the sign")
    return hist, deltas


def integrate(counts, den, n, clip, unit):
    """Propagate integer lower masses with a sparse transition matrix.

    Each entry is floored once after all incoming contributions are
    combined, including at the clipping endpoints. The transition is
    nonnegative and substochastic. Thus the exact missing L1 mass after
    n steps is (sum(counts)/den)^n - sum(state)/unit and is at most
    n*(2*clip+1)/unit. Exclusive observations have zero conditional error.
    """
    width = 2*clip+1
    kept = sum(counts.values())
    require(0 < kept <= den and min(counts.values()) > 0, "invalid probability mass")
    matrix = [[] for _ in range(width)]
    for source in range(width):
        destinations = Counter()
        for step, count in counts.items():
            dest = min(width-1, max(0, source+step))
            destinations[dest] += count
        require(sum(destinations.values()) == kept, "incorrect clipped column mass")
        for dest, count in destinations.items():
            matrix[dest].append((source, count))

    state = [0]*width
    state[clip] = unit
    for _ in range(n):
        new = []
        for terms in matrix:
            total = 0
            for src, c in terms:
                total += state[src]*c
            new.append(total//den)
        state = new
    missing = Q(kept, den)**n - Q(sum(state), unit)
    require(0 <= missing <= Q(n*width, unit), "rounding loss outside proven bound")
    return state, missing


def crossing(a, b):
    """Move states from the second to the first decision, highest first.

    Starting with all decisions for the second law, the difference of
    the two unnormalized errors is sum(a). Transferring state i reduces
    this difference by a[i]+b[i]. The crossing minimizes the larger
    rounded error over randomized thresholds.
    """
    difference = sum(a)
    for i in reversed(range(len(a))):
        jump = a[i]+b[i]
        if difference < jump:
            return i, Q(difference, jump)
        difference -= jump
    raise ValueError("missing threshold crossing")


def validate(c):
    parameters = dict(n=N, m=M, clip=CLIP, scale=SCALE, unit=UNIT, denom=DEN)
    fields = "key first second threshold choose_first first_bound second_bound separates"
    require(type(c) is dict and set(c) == set(parameters) | set(fields.split()),
            "unexpected likelihood fields")
    require(c["key"] == "w008", "wrong question panel or scorer key")
    for k, v in parameters.items():
        require(type(c[k]) is int and c[k] == v, f"expected {k}={v}")
    require(type(c["threshold"]) is int and abs(c["threshold"]) <= CLIP,
            "invalid decision threshold")
    require(0 <= rational(c, "choose_first") <= 1, "invalid boundary probability")
    for key in ("first", "second"):
        require(type(c[key]) is list and all(type(pair) is list and len(pair) == 2 and
                all(type(x) is int for x in pair) for pair in c[key]),
                f"malformed {key} count table")


def decimal(q, up=False, places=25):
    scale = 10**places
    d, rem = divmod(q.numerator*scale, q.denominator)
    d += int(up and bool(rem))
    return f"{d//scale}.{d%scale:0{places}d}"


def verify(c, root):
    validate(c)
    labels, scores, moves, bounds = inputs(root)
    hist, deltas = reconstruct(labels, scores, moves, bounds)
    for key, counts in zip(("first", "second"), hist, strict=True):
        require(sorted(counts.items()) == [tuple(pair) for pair in c[key]],
                f"{key} slate counts disagree with reconstructed score-label law")

    (a, loss_a), (b, loss_b) = [integrate(h, DEN, N, CLIP, UNIT) for h in hist]
    i, p = crossing(a, b)
    require(i-CLIP == c["threshold"] and p == rational(c, "choose_first"),
            "threshold or boundary randomization differs from the reconstructed test")
    # Under the first law the error is below threshold or rejection at a tie.
    # Under the second it is above threshold or acceptance at a tie.
    errors = [(sum(a[:i]) + (1-p)*a[i])/UNIT,
              (sum(b[i+1:]) + p*b[i])/UNIT]
    require(errors[0] == errors[1], "rounded directional errors differ")
    allowance = Q(N*(2*CLIP+1), UNIT)
    print(f"GPQA_8B/{SCORER}, {len(moves)} changed rows, "
          f"{sum(map(len, moves.values()))//2} swaps, A64-A8 signs {tuple(int(x>0)*2-1 for x in deltas)}")
    print(f"Verified both slate laws, {M} draws each, {N} slates, clip +/-{CLIP}")
    print(f"Choose first above {i-CLIP}, on equality with probability {p}")
    for key, lower, lost in zip(("first", "second"), errors, (loss_a, loss_b), strict=True):
        certified = rational(c, key+"_bound")
        require(certified == lower+allowance, f"incorrect {key} error certificate")
        upper = lower+lost
        require(lower <= upper <= certified < Q(1, 20),
                f"{key} law fails the strict 5% guarantee")
        print(f"{key}: error in [{decimal(lower)}, {decimal(upper, True)}], "
              f"certificate <= {decimal(certified, True)}")
    require(c["separates"] is True, "incorrect separation flag")
    print("PASS: both directional errors strictly below 0.05 including rounding")


def self_test():
    require([increment(2, 1), increment(1, 2), increment(1, 1),
             increment(3, 2), increment(2, 3)] == [16, -16, 0, 9, -9], "increments")
    # One atom is exclusive on each side, with different surviving masses.
    left = Counter({(0, 0): 2, (1, 1): 1})
    right = Counter({(0, 0): 1, (1, 0): 2})
    require(list(slate_counts(left, right)) == [{128: 256}, {128: 1}],
            "support-exclusive observations")
    require(winner_numerator(Counter({(1, 1): 1, (1, 0): 1, (0, 0): 1}), 2) == 4,
            "uniform tie handling")
    require(crossing([1, 7, 3], [3, 5, 1]) == (1, Q(7, 12)), "threshold crossing")
    # Compare to literal paths with repeated saturation and loss of exclusive paths.
    for steps, den, clip in [((-4, -1, 3, 3), 5, 2), ((-1, 0, 2), 3, 1), ((0,), 2, 2)]:
        unit, n = 2**17, 4
        state, lost = integrate(Counter(steps), den, n, clip, unit)
        brute = Counter()
        for path in product(steps, repeat=n):
            value = 0
            for jump in path:
                value = max(-clip, min(clip, value+jump))
            brute[value] += 1
        gaps = [Q(brute[j-clip], den**n)-Q(x, unit) for j, x in enumerate(state)]
        require(min(gaps) >= 0 and sum(gaps) == lost, "clipping and rounding enclosure")
    print("PASS: synthetic checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("certificate", type=Path, nargs="?")
    parser.add_argument("--root", type=Path, default=Path("."), help="unpacked release root")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test == bool(args.certificate):
        parser.error("provide likelihood.json [--root DIR] or --self-test")
    try:
        if args.self_test:
            self_test()
        else:
            verify(read_json(args.certificate), args.root)
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, BadZipFile,
            ArithmeticError, RecursionError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
