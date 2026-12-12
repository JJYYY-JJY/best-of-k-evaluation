"""Integer accuracy for 100 equally likely draws with tied scores."""
from fractions import Fraction as Q
import numpy as np

H = 100


def value(y, ends, k):
    """Integer verification, exploiting (a-b) divides a^k-b^k."""
    prefix = np.flatnonzero(ends)
    lens = np.diff(np.r_[-1, prefix])
    pos = prefix % H+1
    hits = np.add.reduceat(y.ravel(), np.r_[0, prefix[:-1]+1])
    total = 0
    for a, c, w in zip(pos, hits, lens):
        if not c:
            continue
        a, c, w = int(a), int(c), int(w)
        q, r = divmod(a**k-(a-w)**k, w)
        assert not r
        total += c*q
    return Q(total, len(y)*H**k)
