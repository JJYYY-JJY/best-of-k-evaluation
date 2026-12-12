"""Prespecified mixed-depth evaluations for A16 - A8 and 4,800 scores.

Run from the unpacked supplement using Python 3.11+. One queried label on each
independent slate. Use depth_schedule before generation. Keep the stated row
order and use independent generation, ordering and annotation randomness.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
import json
from math import comb, lcm, sqrt
from itertools import accumulate
from functools import lru_cache
from pathlib import Path

from check_mixture import design
from evaluator import MergedPlan, _answers, _draw, _order, _rows, _score_rows, plan_merged, plan_votes


_TWO = ((15, 104), (24, 135))
_EIGHT = ((7, 19), (13, 94), (23, 26), (27, 73), (28, 22), (44, 1), (48, 3), (72, 1))
_CERTIFICATE = "111977352201423f14429eb2b0a742a3ba048417a5f5684df37b0346e6a2d34e"


def depth_schedule(method):
    """Depth by global row. Use 'two' for equal votes or 'eight' for lower RMSE."""
    if method not in ("two", "eight"):
        raise ValueError("Choose 'two' or 'eight' before generating any slates")
    sizes = _TWO if method == "two" else _EIGHT
    return tuple(d for d, n in sizes for _ in range(n))


def _components(method):
    if method == "two":
        for (d, n), tickets in zip(_TWO, design(), strict=True):
            # Norm 2*n/717 gives every signed vote the same weight 1/717.
            yield d, n, tickets, 1, F(2*n, 717*sum(map(abs, tickets)))
    else:
        source = Path(__file__).resolve().parent / "tables/mixed/mixed_certificates.json"
        data = source.read_bytes()
        if sha256(data).hexdigest() != _CERTIFICATE:
            raise ValueError("Expected the exact released mixed-depth certificate")
        doc = json.loads(data)
        record = next(x for x in doc["designs"] if x["cap"] == 300)
        groups = record["primal"]["groups"]
        if tuple((g["d"], g["n"]) for g in groups) != _EIGHT:
            raise ValueError("Unexpected schedule in the certificate")
        for g in groups:
            yield g["d"], g["n"], g["C"], doc["UNIT"], F(g["alpha"])


@dataclass(frozen=True)
class TwoDepthResult:
    vote_sum: int
    delta: F  # unbiased

    @property
    def shrunk(self):
        """Lower worst-case MSE. The irrational multiplier is evaluated as a float."""
        return sqrt(239) / (1+sqrt(239)) * float(self.delta)

    def decision(self):
        """The total number of votes is odd, giving a strict majority."""
        if abs(self.vote_sum) > 239 or self.vote_sum % 2 == 0:
            raise ValueError("Unexpected vote sum")
        return 1 if self.vote_sum > 0 else -1


@dataclass(frozen=True)
class EightDepthResult:
    delta: F  # biased


@dataclass(frozen=True)
class MixedPlan:
    method: str
    parts: tuple
    merge: bool

    @property
    def queries(self):
        return tuple((first+r, j) for first, _, p in self.parts for r, j in p.queries)

    def evaluate(self, answers):
        """Use exactly the binary labels for the planned (global row, index) keys."""
        _answers(self.queries, answers)
        delta, total = F(0), 0
        for first, alpha, p in self.parts:
            result = p.evaluate({(r, j): answers[first+r, j] for r, j in p.queries})
            delta += alpha * result.center
            if not self.merge:
                total += result.positive-result.negative
        if self.merge:
            return MergedEstimate(delta, len(self.queries), self.method == "two")
        if self.method == "eight":
            return EightDepthResult(delta)
        if delta != F(total, 717):
            raise ArithmeticError("Inconsistent vote weights")
        return TwoDepthResult(total, delta)


@dataclass(frozen=True)
class MergedEstimate:
    delta: F
    labels: int
    unbiased: bool

    @property
    def shrunk(self):
        if not self.unbiased:
            raise ValueError("The eight-depth estimate already includes shrinkage")
        return sqrt(239) / (1+sqrt(239)) * float(self.delta)


@lru_cache(maxsize=1024)
def _correction(below, size, omit):
    """Expected magnitude removed at a depth-24 block by a uniform 15-subset."""
    def lost(k):
        if omit == "constant":
            return 10*int(k == 15)
        return 9*int(k >= 3)+int(k >= 5)
    ways = sum(comb(size, k)*comb(below, 15-k)*lost(k)
               for k in range(1, min(15, size)+1))
    return F(208*ways, 717*10*comb(24, 15))


def _adjusted_blocks(s, tickets, weight, omit):
    """Signed ticket sums after correction, before the outer factor weight."""
    j, d = 0, len(s)
    while j < d:
        k = j+1
        while k < d and s[k] == s[j]:
            k += 1
        w = F(sum(tickets[j:k]))
        if d == 15:
            if k == d and (omit == "top" or j == 0):
                w = F(0)
        elif d == 24:
            w -= _correction(j, k-j, omit)/weight
        else:
            raise ValueError("Adjustment requires the two-depth schedule")
        yield j, w
        j = k


def _adjusted(rows, rng, tickets, weight, omit):
    rows, d = _rows(rows, 8, 16, rng, custom_vote=True)
    picks = []
    for r, row in enumerate(rows):
        order = _order(row, rng)
        sorted_scores = tuple(row[j] for j in order)
        blocks = list(_adjusted_blocks(sorted_scores, tickets, weight, omit))
        den = lcm(*(w.denominator for _, w in blocks))
        prefix = tuple(accumulate(abs(w.numerator)*(den//w.denominator) for _, w in blocks))
        if prefix[-1]:
            j, w = blocks[_draw(prefix, rng)]
            # The first index of a uniformly shuffled tie block is a uniform member.
            signed = F(prefix[-1] if w > 0 else -prefix[-1], den)
            picks.append((r, order[j], signed))
    # The two groups together, rather than either group alone, are unbiased.
    return MergedPlan(len(rows), d, 8, 16, tuple(picks), False)


def plan_double(scores, rng, *, method, merge=False, omit=None):
    """Plan one-label estimates for the selected 4,800-score design.

    Set merge=True to exploit visible ties for estimation only. This changes
    the distribution of the estimate and invalidates the majority test.
    For method="two" and merge=True, omit="top" transfers only coefficients
    strictly below the top score. The weaker omit="constant" skips only
    fully constant slates. Both include the required deep compensation.
    """
    if type(merge) is not bool:
        raise TypeError("merge is a Boolean")
    if omit is not None and (method != "two" or not merge or omit not in ("top", "constant")):
        raise ValueError("omit='top' or 'constant' requires method='two' and merge=True")
    planner = plan_merged if merge else plan_votes
    depths = depth_schedule(method)
    rows = _score_rows(scores)
    if tuple(map(len, rows)) != depths:
        raise ValueError("Pass all rows in the order given by depth_schedule(method)")
    start = 0
    parts = []
    for d, n, c, den, weight in _components(method):
        if omit is None:
            plan = planner(rows[start:start+n], 8, 16, rng, coefficients=c, denominator=den)
        else:
            plan = _adjusted(rows[start:start+n], rng, c, weight, omit)
        if (plan.n, plan.d) != (n, d):
            raise ArithmeticError("Unexpected dimensions")
        parts.append((start, weight, plan))
        start += n
    if start != len(rows):
        raise ArithmeticError("Incomplete allocation")
    return MixedPlan(method, tuple(parts), merge)
