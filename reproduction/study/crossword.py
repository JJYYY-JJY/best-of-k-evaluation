"""Exact length-8 word counts on sorted 100-position slates.

From this directory, compile once with:
    mkdir -p out
    c++ -std=c++17 -O3 -march=native -fPIC -shared crossword.cpp -o out/crossword.so
Run the independent, synthetic checks with: python3 crossword.py
"""
import ctypes
from pathlib import Path

import numpy as np


_lib = ctypes.CDLL(str(Path.cwd() / "out" / "crossword.so"))
_u8 = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
_i64 = np.ctypeslib.ndpointer(dtype=np.int64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
_lib.checkwords.argtypes = [ctypes.c_int, _u8, _u8, _i64]
_lib.checkwords.restype = None


def _binary(x, name):
    a = np.asarray(x)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] != 100:
        raise ValueError(f"{name} must have shape (n, 100) or (100,)")
    if a.dtype.kind not in "biuf":
        raise TypeError(f"{name} must contain binary numbers")
    if a.dtype.kind != "b" and a.size:
        if a.dtype.kind == "f":
            valid = ((a == 0) | (a == 1)).all()
        else:
            valid = a.max() <= 1 and (a.dtype.kind == "u" or a.min() >= 0)
        if not valid:
            raise ValueError(f"{name} must contain only zeros and ones")
    return np.ascontiguousarray(a, dtype=np.uint8)


def compute(y, ends):
    """Return (n, 256) int64 numerators with common denominator 100**8.

    y and ends are binary arrays with one row per question in ascending
    score order. ends[i,j] marks the LAST position of a tied score group.
    Each word's lowest-ranked label is its most significant bit. A single
    100-element vector is treated as a one-row batch.
    """
    y = _binary(y, "y")
    ends = _binary(ends, "ends")
    if y.shape != ends.shape:
        raise ValueError("y and ends must have the same shape")
    if not ends[:, -1].all():
        raise ValueError("the final position must terminate a score group")
    n = y.shape[0]
    if n > np.iinfo(np.int32).max:
        raise OverflowError("row count exceeds C int range")
    out = np.empty((n, 256), dtype=np.int64)
    _lib.checkwords(n, y, ends, out)
    return out


def _self_test():
    from itertools import product
    from math import comb

    # Four equiprobable atoms, replicated 25 times to get 100 positions.
    # The two tied atoms have opposite labels. Stable sorting by score uses
    # draw index as priority, equivalent to iid tie priorities by exchangeability.
    scores = (0, 1, 1, 2)
    labels = (1, 0, 1, 0)
    brute = np.zeros(256, dtype=np.int64)
    for draws in product(range(4), repeat=8):
        word = 0
        for i in sorted(draws, key=scores.__getitem__):
            word = (word << 1) | labels[i]
        brute[word] += 25**8
    mixed = np.repeat(labels, 25)
    mixed_end = np.zeros(100, dtype=bool)
    mixed_end[[24, 74, 99]] = True
    np.testing.assert_array_equal(compute(mixed, mixed_end)[0], brute)

    # Low-score zero, high-score one. Only increasing binary words can occur.
    low_high = np.arange(100) >= 60
    increasing = np.zeros(256, dtype=np.int64)
    for k in range(9):
        increasing[(1 << k) - 1] = comb(8, k) * 40**k * 60**(8-k)
    one_group = np.arange(100) == 99
    all_tied = np.array([40**i.bit_count() * 60**(8-i.bit_count())
                         for i in range(256)], dtype=np.int64)
    distinct = np.ones(100, dtype=bool)
    ys = np.stack([low_high, low_high, ~low_high, mixed, mixed[::-1]])
    flags = np.stack([distinct, one_group, distinct, mixed_end, mixed_end])
    got = compute(np.asfortranarray(ys), flags)
    assert got.dtype == np.int64 and got.shape == (5, 256)
    np.testing.assert_array_equal(got, np.stack(
        [increasing, all_tied, increasing[::-1], brute, brute[::-1]]))
    np.testing.assert_array_equal(got.sum(axis=1), np.full(5, 100**8))
    assert compute(ys[:0], flags[:0]).shape == (0, 256)
    print("OK: exhaustive mixed tie, ordered and tied closed forms, batch, normalization, empty input")


if __name__ == "__main__":
    _self_test()
