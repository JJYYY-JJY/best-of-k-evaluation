"""Exact finite checks for the alternating Chebyshev construction, Python >= 3.10.

Words read highest percentile first. For N=m+1 let z=exp(pi*i/N).
A coefficient tuple p is in increasing powers of z. The returned
numerators are 4**r times the word probabilities in the plus world.
The minus-world probability at w is the plus-world probability at ~w.
There are no floating-point operations. The algorithm costs exponentially
many operations in m because all labels of all words are retained.
"""
import argparse
from contextlib import nullcontext
from functools import lru_cache
import json
from math import comb


def _positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive integer")


def _check(ok, *diagnostic):
    if not ok:
        raise ArithmeticError(diagnostic)


def _divide(a, b):
    """Divide in Z[x] by a monic b. Return quotient and degree-padded remainder."""
    if not b or b[-1] != 1:
        raise ValueError("nonmonic divisor")
    d = len(b) - 1
    work = list(a) + [0] * max(0, d - len(a))
    quotient = [0] * (len(work) - d)
    for k in reversed(range(len(quotient))):
        c = work[d+k]
        quotient[k] = c
        if c:
            for j, bj in enumerate(b):
                work[k+j] -= c*bj
    while quotient and not quotient[-1]:
        quotient.pop()
    return tuple(quotient), tuple(work[:d])


@lru_cache(None)
def cyclotomic(n):
    """Phi_n, using x^n-1 = product_{d|n} Phi_d."""
    _positive(n)
    p = (-1,) + (0,)*(n-1) + (1,)
    for d in range(1, n):
        if n % d == 0:
            p, rem = _divide(p, cyclotomic(d))
            _check(not any(rem), "cyclotomic division", n, d, rem)
    return p


def _times_width(p, j):
    """Multiply by x^j+x^(-j)-x^(j+1)-x^(-j-1) modulo x^L-1."""
    L = len(p)
    return tuple(p[(i-j) % L] + p[(i+j) % L]
                 - p[(i-j-1) % L] - p[(i+j+1) % L] for i in range(L))


def _layers(m, max_r):
    """All cyclic polynomials through max_r, indexed by length then binary word."""
    N = m+1
    zero = (0,)*(2*N)
    P = [[zero]*(1 << r) for r in range(max_r+1)]
    P[0][0] = (1,) + zero[1:]
    for j in range(N):
        bit = 1 - j % 2
        # Keep the t=0 terms in place. Descending r means all sources
        # are still from the previous interval, even when labels repeat.
        for r in reversed(range(max_r)):
            for w, p in enumerate(P[r]):
                if p == zero:
                    continue
                v, term = w, p
                for t in range(1, max_r-r+1):
                    term = _times_width(term, j)
                    v = 2*v + bit
                    c = comb(r+t, t)
                    old = P[r+t][v]
                    P[r+t][v] = tuple(x + c*y for x, y in zip(old, term, strict=True))
    return P


def word_numerators(m, r=None):
    """Map each length-r bit string to 4**r P_+(w) mod Phi_{2(m+1)}."""
    _positive(m)
    r = m if r is None else r
    _positive(r)
    phi = cyclotomic(2*(m+1))
    return {format(w, f"0{r}b"): _divide(p, phi)[1]
            for w, p in enumerate(_layers(m, r)[r])}


def _walsh(masses):
    """Index mask S gives sum_w mass(w) product_{i in S}(2*w_i-1)."""
    out = list(masses)
    stride = 1
    while stride < len(out):
        for start in range(0, len(out), 2*stride):
            for i in range(start, start+stride):
                a, b = out[i], out[i+stride]
                out[i] = tuple(x+y for x, y in zip(a, b, strict=True))
                out[i+stride] = tuple(y-x for x, y in zip(a, b, strict=True))
        stride *= 2
    return out


def _check_product(a, b, quotient, phi):
    """Re-expand a-b = quotient*phi in Z[x], separate from long division."""
    diff = [x-y for x, y in zip(a, b, strict=True)]
    for i, c in enumerate(quotient):
        for j, d in enumerate(phi):
            diff[i+j] -= c*d
    _check(not any(diff), "certificate product", diff)


def check(m, emit=None):
    """Check every word and odd product at 1 <= r <= m for this fixed m.

    Raises ArithmeticError on a failed identity, including under python -O.
    If supplied, emit(record) receives JSON-ready polynomial certificates,
    one per word. The record's plus and minus polynomials are cyclic
    representatives BEFORE reduction modulo Phi, scaled by 4**r.
    """
    _positive(m)
    N = m+1
    phi = cyclotomic(2*N)
    zero = (0,)*(len(phi)-1)
    layers = _layers(m, N)
    words = odd = 0
    for r in range(1, m+1):
        row = layers[r]
        _check(len(row) == 1 << r, "coverage", m, r)
        masses = []
        for w, a in enumerate(row):
            b = row[((1 << r)-1) ^ w]
            delta = tuple(x-y for x, y in zip(a, b, strict=True))
            q, rem = _divide(delta, phi)
            _check(rem == zero, "complement", m, r, w, rem)
            _check_product(a, b, q, phi)
            masses.append(_divide(a, phi)[1])
            words += 1
            if emit is not None:
                emit(dict(m=m, r=r, word=format(w, f"0{r}b"),
                          plus=a, minus=b, phi=phi, quotient=q))
        moments = _walsh(masses)
        _check(moments[0] == (4**r,) + zero[1:], "normalization", m, r, moments[0])
        for mask, val in enumerate(moments):
            if mask.bit_count() % 2:
                _check(val == zero, "odd product", m, r, mask, val)
                odd += 1
        # The number of 1 labels disregarding rank has the Bin(r,1/2) law.
        totals = [[0]*len(zero) for _ in range(r+1)]
        for w, p in enumerate(masses):
            count = totals[w.bit_count()]
            for i, x in enumerate(p):
                count[i] += x
        for k, total in enumerate(totals):
            _check(tuple(total) == ((2**r)*comb(r, k),) + zero[1:],
                   "label counts", m, r, k, total)
    _check(words == 2**(m+1)-2 and odd == 2**m-1, "total coverage", m, words, odd)
    # Negative control: r=N must break cancellation, including its sign
    # and normalization. The leading bit is the highest-ranked observation.
    edge = layers[N]
    half = 1 << (N-1)
    top = tuple(sum(col[half:])-sum(col[:half]) for col in zip(*edge, strict=True))
    gap = _divide(top, phi)[1]
    _check(gap == (4*N,) + zero[1:], "first nonzero gap", m, gap)
    return dict(m=m, lengths_checked=[1, m], words=words, odd_products=odd,
                cyclotomic_order=2*N, degree=len(zero),
                next_r=N, next_top_gap_numerator=N, next_top_gap_denominator=4**m)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-m", type=int, default=12, help="check m=1 through this value")
    parser.add_argument("--certificates", help="write all polynomial witnesses as new JSONL file")
    args = parser.parse_args()
    _positive(args.max_m)
    stream = (open(args.certificates, "x", encoding="utf-8")
              if args.certificates else nullcontext())
    with stream as out:
        def write(record):
            out.write(json.dumps(record, separators=(",", ":")) + "\n")
        for m in range(1, args.max_m+1):
            result = check(m, write if out is not None else None)
            print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
