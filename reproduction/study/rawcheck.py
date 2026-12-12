"""Raw-index Monte Carlo check for the 8 -> 16 decision. NumPy >= 1.20.

No simulation on import. The caller supplies the sign of the analytic change,
not a sign estimated from these simulations. Example integration:

    for i, (panel, name) in enumerate(CELLS):
        # Load the corresponding raw y and score matrices and exact sign.
        for d, n_votes, c in designs("out/frontiers.json"):
            result = simulate(y, scores, c, sign, d, n_votes, [master_seed, i, d])

Use a separate seed (or integer seed sequence) for each cell and depth.
A8 and A16 are diagnostic winner accuracies with paired prefixes on an
independent simulation stream. Only the vote stream consumes the stated
decision budget. All rates are fractions, not percentage points.
"""
import json
from math import comb, sqrt
from operator import index
from pathlib import Path

import numpy as np


# Fixed before inspecting labels, outcomes, or analytic performance.
CELLS = (
    ("GPQA_8B", "ArmorRM_scores"),
    ("MMLU_70B", "QwenPRM_max_scores"),
    ("MMLU-Pro_8B", "EurusPRMStage2_min_scores"),
    ("MATH500_70B", "GRM_scores"),
)
EPISODES = 2048


def primary_c(path):
    """Extract the unique ascending-rank coefficient vector for m=L=8, K=16."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    selected = [z for z in rows if (z["m"], z["L"], z["K"], z["n"]) == (8, 8, 16, 500)]
    if len(selected) != 1:
        raise ValueError("Expected one primary coefficient vector")
    row = selected[0]
    if len(row["C"]) != 8 or row["denom"] <= 0:
        raise ValueError("Bad primary coefficients")
    return np.asarray(row["C"], dtype=np.float64) / row["denom"]


def direct_c(d, L=8, K=16):
    """Coefficients at ascending ranks 1..d. Subtract exactly before conversion."""
    if not 1 <= L < K <= d:
        raise ValueError("Require 1 <= L < K <= d")
    a, b = comb(d, K), comb(d, L)
    numer = [comb(i, K-1)*b - comb(i, L-1)*a for i in range(d)]
    if sum(numer) != 0:
        raise ArithmeticError("Direct rank coefficients do not sum to zero")
    return np.array([v/(a*b) for v in numer], dtype=np.float64)


def designs(path):
    """The three (depth, independent votes per decision, coefficients) tuples."""
    return ((8, 500, primary_c(path)), (16, 4000//16, direct_c(16)),
            (24, 4000//24, direct_c(24)))


def _query(y, q, idx, score, wanted, rng):
    """Reveal just one label at the selected score, uniform among tied draws.

    A single queried rank from a random ordering of its tie block is uniform
    over the block's occurrences. Duplicates therefore get their multiplicity.
    No precomputed profile, expected label, or weighted rank CDF is used.
    """
    matches = score == wanted[:, None]
    size = matches.sum(axis=1)
    offset = rng.integers(low=0, high=size, size=size.shape)
    position = (matches.cumsum(axis=1, dtype=np.int32) > offset[:, None]).argmax(axis=1)
    raw_index = idx[np.arange(len(q)), position]
    return y[q, raw_index] == 1, int(np.count_nonzero(size > 1))


def _winners(y, scores, count, rng):
    # A fresh uniform question for every paired diagnostic. Prefix and full
    # winners share the candidate draws, with a fresh random tie at each size.
    q = rng.integers(len(y), size=count)
    idx = rng.integers(100, size=(count, 16))
    s = scores[q[:, None], idx]
    a, ties8 = _query(y, q, idx[:, :8], s[:, :8], s[:, :8].max(axis=1), rng)
    b, ties16 = _query(y, q, idx, s, s.max(axis=1), rng)
    return (int(a.sum()), int(b.sum()), int(np.count_nonzero(a != b)), ties8, ties16)


def _votes(y, scores, c, probs, count, rng):
    # Each vote gets a new question, even inside a single majority episode.
    q = rng.integers(len(y), size=count)
    idx = rng.integers(100, size=(count, len(c)))
    s = scores[q[:, None], idx]
    rank = rng.choice(len(c), size=count, p=probs)
    wanted = np.sort(s, axis=1)[np.arange(count), rank]
    label, ties = _query(y, q, idx, s, wanted, rng)
    # Positive iff sign(c_j)*(2Y-1) = +1. Zero coefficients have zero mass.
    return label == (c[rank] > 0), ties


def _mean_se(total, sum_squares, n):
    """Mean and Monte Carlo SE using the unbiased sample variance."""
    return total/n, sqrt(max(0.0, sum_squares - total*total/n) / (n*(n-1)))


def _rate(out, key, hits, n):
    """Add Bernoulli estimate, MC SE and pointwise 95% Wilson interval."""
    p, se = _mean_se(hits, hits, n)
    z = 1.959963984540054
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    radius = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    out[key] = p
    out[key+"_se"] = se
    out[key+"_lo"] = max(0.0, center-radius)
    out[key+"_hi"] = min(1.0, center+radius)


def simulate(y, scores, c, sign, d, n_votes, seed, episodes=EPISODES, *, batch_votes=16384):
    """Return a flat numeric dictionary for one panel, scorer and rule.

    y and scores have shape [Q,100], binary labels and higher-is-better
    scores. c is the ascending-rank vector, sign is sign(A16-A8) from
    outside the simulator. Use seed=int or a sequence of nonnegative ints.
    p_plus estimates P(vote favors 16), signed_mean = 2*p_plus-1.
    signed_wrong uses a fair random coin on tied majorities. wrong_half
    integrates out just that coin. At sign=0 there is no true wrong side,
    so we compare to fair random targets and use 1/2 for wrong_half.
    The analytic opportunity loss is zero for such a flat target.

    A8, A16 and delta are computed on a separate diagnostic stream of
    episodes*n_votes fresh questions. delta_se uses paired differences.
    Memory is O(max(batch_votes,n_votes) * max(16,d)) beyond the panel
    and input validation. No numerical sampling results enter the design.
    """
    d, n_votes, episodes, batch_votes = map(index, (d, n_votes, episodes, batch_votes))
    if d < 1 or n_votes < 1 or episodes < 2 or batch_votes < 1:
        raise ValueError("Need positive depth, votes and batch size, and at least two episodes")
    if sign not in (-1, 0, 1):
        raise ValueError("Supply the analytic sign as -1, 0 or +1")
    sign = int(sign)
    y, scores = np.asarray(y), np.asarray(scores)
    if y.ndim != 2 or y.shape[1] != 100 or not len(y) or scores.shape != y.shape:
        raise ValueError("Expected matching nonempty [Q,100] arrays")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("Labels must be binary")
    if scores.dtype.kind not in 'biuf' or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite real numbers")
    c = np.asarray(c, dtype=np.float64)
    amp = float(np.abs(c).sum())
    if c.shape != (d,) or not np.isfinite(amp) or amp <= 0:
        raise ValueError("Need d finite coefficients with positive L1 norm")
    probs = np.abs(c) / amp
    vote_rng, coin_rng, diag_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    )
    per_batch = max(1, batch_votes // n_votes)
    hits8 = hits16 = changed = tie8 = tie16 = 0
    plus = tie_query = ties = choose16 = wrong = strict_wrong = 0
    for start in range(0, episodes, per_batch):
        b = min(per_batch, episodes-start)
        count = b*n_votes
        positive, query_ties = _votes(y, scores, c, probs, count, vote_rng)
        tie_query += query_ties
        yes = positive.reshape(b, n_votes).sum(axis=1)
        plus += int(yes.sum())
        margin = 2*yes - n_votes
        tied = margin == 0
        ties += int(tied.sum())
        # Draw independent fair coins, including a fresh one for every tie.
        decision = (margin > 0) | (tied & (coin_rng.integers(2, size=b) == 1))
        choose16 += int(decision.sum())
        if sign:
            wrong += int(np.count_nonzero(decision != (sign > 0)))
            strict_wrong += int(np.count_nonzero(sign*margin < 0))
        else:
            wrong += int(np.count_nonzero(decision != coin_rng.integers(2, size=b)))
        a, z, mismatch, t8, t16 = _winners(y, scores, count, diag_rng)
        hits8 += a
        hits16 += z
        changed += mismatch
        tie8 += t8
        tie16 += t16

    n = episodes*n_votes
    out = dict(d=d, n_votes=n_votes, episodes=episodes, trials=n,
               generation_cost=d*n_votes, sign=sign, amp=amp,
               hits8=hits8, hits16=hits16, winner_disagreements=changed,
               positive_votes=plus, majority_ties=ties, wrong_episodes=wrong,
               query_tie_rate=tie_query/n, winner8_tie_rate=tie8/n,
               winner16_tie_rate=tie16/n)
    _rate(out, "A8", hits8, n)
    _rate(out, "A16", hits16, n)
    out["delta"], out["delta_se"] = _mean_se(hits16-hits8, changed, n)
    _rate(out, "p_plus", plus, n)
    out["signed_mean"] = 2*out["p_plus"]-1
    out["signed_mean_se"] = 2*out["p_plus_se"]
    out["p_aligned"] = (1 + sign*out["signed_mean"])/2
    out["p_aligned_se"] = abs(sign)*out["p_plus_se"]
    _rate(out, "choose16", choose16, episodes)
    _rate(out, "signed_wrong", wrong, episodes)
    _rate(out, "majority_tie_rate", ties, episodes)
    if sign:
        out["wrong_half"], out["wrong_half_se"] = _mean_se(
            strict_wrong + 0.5*ties, strict_wrong + 0.25*ties, episodes)
    else:
        out.update(wrong_half=0.5, wrong_half_se=0.0)
    return out
