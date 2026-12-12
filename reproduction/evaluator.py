"""Plan labels before reading answers. Standard library only, Python 3.10+.

Example from a shell in this directory (the answers here are toy annotations):

    python3 - <<'PY'
    from random import Random
    from evaluator import plan_pairs, plan_prefix, plan_votes
    scores = [[20, 5], [1, 3], [7, 7]]
    plan = plan_pairs(scores, L=1, K=2, h=2, rng=Random(91))
    print(plan.queries)  # zero-based (row, original candidate index)
    result = plan.evaluate({(0, 0): 1, (0, 1): 0, (1, 0): 0, (1, 1): 1})
    print(result.delta, result.p_value())  # 1/3 1/2
    prefix = plan_prefix(scores, L=1, K=2, h=1, rng=Random(93))
    print(prefix.queries)  # alternative plan with at most one pair
    votes = plan_votes(scores, L=1, K=2, rng=Random(92))
    print(votes.queries)  # a separate one-label plan
    PY

Each row is one independently drawn question with d conditionally iid scored
candidates. Higher scores win. Fix the scoring rule, budgets, coefficients,
number of rows and seed before inspecting evaluation outcomes or scores. Use a fresh Random stream
for independent designs. Save the plan and original row order when requesting
annotations. Give annotators the requested candidates without scores or rank
orientations. Supply exactly the requested keys, with binary int/bool answers.

All procedures target Delta = A_K - A_L, in accuracy units. All returned
estimates and p-values are fractions.Fraction. For paired designs and exact
rank weights the unbiasedness claim
averages over fresh data and plan randomness. It does not hold in general
for adaptively generated candidates, rank-dependent labeling accuracy or
joint scoring that depends on the other candidates. The paired sign test
requires iid slates from the same question distribution. Its p-value does
not condition on the observed scores or individual question identities.
It applies only to plan_pairs. Prefix, block, pilot and vote results have
no such test. See SDK.md for budget and decision conventions.
"""
from bisect import bisect_right
from collections.abc import Mapping, Set
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import accumulate
from math import comb, isfinite, lcm
from random import Random


def _integer(x, name, minimum=1):
    if type(x) is not int or x < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return x


def _check_rng(rng):
    if not isinstance(rng, Random):
        raise TypeError("Pass an instance of random.Random")


def _budgets(d, L, K, *, custom_vote=False):
    _integer(L, "L")
    _integer(K, "K", L+1)
    _integer(d, "slate depth", 1 if custom_vote else L)


def _direct(d, L, K):
    _budgets(d, L, K)
    if d < K:
        raise ValueError("Exact direct ranks require d >= K")
    a, b = comb(d, K), comb(d, L)
    den = lcm(a, b)
    x, y = den//a, den//b
    # Offset i represents ascending rank j=i+1. comb(i,k) vanishes for i<k.
    nums = tuple(x*comb(i, K-1) - y*comb(i, L-1) for i in range(d))
    return nums, den


def rank_weights(d, L, K):
    """Exact c_j for j = 1,...,d in ascending score order, d >= K > L >= 1."""
    nums, den = _direct(d, L, K)
    return tuple(Fraction(x, den) for x in nums)


def _ordered(values, name):
    # Iterating a mapping reads its keys. A set loses positions and multiplicities.
    if isinstance(values, (Mapping, Set)):
        raise TypeError(f"Pass {name} as an ordered sequence or iterator, without mappings or sets")
    return tuple(values)


def _score_rows(scores):
    if isinstance(scores, (Mapping, Set)):
        raise TypeError("Pass score rows in order, without mappings or sets")
    return tuple(_ordered(row, "each score row") for row in scores)


def _rows(scores, L, K, rng, *, custom_vote=False):
    _check_rng(rng)
    rows = _score_rows(scores)
    if not rows:
        raise ValueError("At least one slate is required")
    d = len(rows[0])
    _budgets(d, L, K, custom_vote=custom_vote)
    for row in rows:
        if len(row) != d:
            raise ValueError("Ragged slates")
        for x in row:
            # In particular, do not round large integers to float for tie checks.
            if type(x) is int or isinstance(x, Fraction):
                continue
            if isinstance(x, float) and isfinite(x):
                continue
            if isinstance(x, Decimal) and x.is_finite():
                continue
            raise ValueError("Scores must be finite int, float, Fraction or Decimal values")
    return rows, d


def _order(row, rng):
    # An independent uniform permutation followed by stable sorting has the
    # same tie law as fresh iid continuous priorities, with no priority collisions.
    order = list(range(len(row)))
    rng.shuffle(order)
    order.sort(key=row.__getitem__)
    return order


def _draw(prefix, rng):
    # Half-open integer intervals. bisect_right jumps over zero masses.
    return bisect_right(prefix, rng.randrange(prefix[-1]))


def _binary_answer(key, value):
    if type(value) not in (int, bool) or value not in (0, 1):
        raise ValueError(f"Expected 0 or 1 at {key}")
    return value


def _answers(keys, labels):
    if not isinstance(labels, Mapping):
        raise TypeError("Answers must be a mapping from (row, index) to a binary label")
    for key, value in labels.items():
        if (type(key) is not tuple or len(key) != 2
                or any(type(i) is not int for i in key)):
            raise ValueError("Expected (row, index) integer keys")
        _binary_answer(key, value)
    if set(labels) != set(keys):
        raise ValueError("Answer keys must match the planned queries exactly")


def _binom_half_cdf(k, n):
    """Exact Pr[Bin(n, 1/2) <= k], using the shorter tail."""
    if k < 0:
        return Fraction(0)
    if 2*k >= n:
        return 1 - _binom_half_cdf(n-k-1, n)
    term = total = 1
    for i in range(1, k+1):
        term = term*(n-i+1)//i
        total += term
    return Fraction(total, 1 << n)


@dataclass(frozen=True)
class PairResult:
    delta: Fraction
    positive: int  # higher-scoring label 1, lower-scoring label 0
    negative: int  # higher-scoring label 0, lower-scoring label 1

    @property
    def discordant(self):
        return self.positive + self.negative

    def p_value(self, alternative="two-sided"):
        """Exact sign test of Delta=0. 'greater' favors K, 'less' favors L.

        Under iid slates and the precommitted plan, condition on the number
        of discordant purchased pairs. Under the null their signs are fair.
        Two-sided uses twice the smaller inclusive tail, capped at one.
        With no discordance all alternatives return 1. No optional stopping
        or multiple-test correction is included.
        """
        a, b = self.positive, self.negative
        if alternative == "greater":
            return _binom_half_cdf(b, a+b)
        if alternative == "less":
            return _binom_half_cdf(a, a+b)
        if alternative == "two-sided":
            return min(Fraction(1), 2*_binom_half_cdf(min(a, b), a+b))
        raise ValueError("Use 'two-sided', 'greater' or 'less'")


@dataclass(frozen=True)
class PairPlan:
    n: int
    d: int
    L: int
    K: int
    h: int
    retained: int  # N before capping
    mass: Fraction  # C_d
    pairs: tuple  # (row, original higher index, original lower index)

    @property
    def queries(self):
        return tuple(sorted((r, i) for r, hi, lo in self.pairs for i in (hi, lo)))

    def evaluate(self, answers):
        """Return the capped unbiased estimate and discordant sign counts."""
        _answers(self.queries, answers)
        positive = negative = 0
        for r, hi, lo in self.pairs:
            diff = int(answers[r, hi]) - int(answers[r, lo])
            positive += int(diff > 0)
            negative += int(diff < 0)
        H = len(self.pairs)
        delta = (self.mass * Fraction(self.retained*(positive-negative), self.n*H)
                 if H else Fraction(0))
        return PairResult(delta, positive, negative)


def plan_pairs(scores, L, K, h, rng):
    """Plan up to h pairs (2h labels), for equal-depth rows with d >= K.

    Draw independent positive and negative ranks with probabilities c+/C
    and c-/C. Skip equal original scores. Sample min(h,N) of the retained
    rows uniformly without replacement. Only plan.queries should be labeled.
    """
    _integer(h, "h")
    rows, d = _rows(scores, L, K, rng)
    nums, den = _direct(d, L, K)
    pos = tuple(accumulate(max(x, 0) for x in nums))
    neg = tuple(accumulate(max(-x, 0) for x in nums))
    if pos[-1] != neg[-1] or pos[-1] <= 0:
        raise ArithmeticError("Invalid signed rank masses")
    kept = []
    for r, row in enumerate(rows):
        order = _order(row, rng)
        hi = order[_draw(pos, rng)]
        lo = order[_draw(neg, rng)]
        if row[hi] != row[lo]:
            kept.append((r, hi, lo))
    selected = rng.sample(kept, h) if len(kept) > h else kept
    return PairPlan(len(rows), d, L, K, h, len(kept), Fraction(pos[-1], den),
                    tuple(sorted(selected)))


def _unequal_pair(row, order, nums, neg, rng):
    """Draw a conditional pair and return its row's unequal-score ticket count.

    For each positive rank i, the negative ranks strictly below its score
    have cumulative integer mass lower. The block for i has nums[i]*lower
    tickets, i.e. nums[i] copies of the eligible negative ticket sequence.
    """
    blocks = []
    lower = total = 0
    for i, idx in enumerate(order):
        if i and row[idx] != row[order[i-1]]:
            lower = neg[i-1]
        if nums[i] > 0 and lower:
            size = nums[i]*lower
            blocks.append((idx, lower, size))
            total += size
    if not total:
        return None
    ticket = rng.randrange(total)
    for hi, lower, size in blocks:
        if ticket < size:
            lo = order[bisect_right(neg, ticket % lower)]
            return hi, lo, total
        ticket -= size
    raise ArithmeticError("Conditional ticket out of range")


@dataclass(frozen=True)
class WeightedResult:
    """Weighted paired estimate. The ordinary conditional sign test is unavailable."""
    delta: Fraction


PrefixResult = WeightedResult  # retain the initial public result name


@dataclass(frozen=True)
class _WeightedPlan:
    n: int
    d: int
    L: int
    K: int
    h: int
    mass: Fraction  # C_d
    probabilities: tuple  # b_i by input row, including zeros
    pairs: tuple  # purchased (row, original higher index, original lower index)
    coefficients: tuple  # one Fraction per purchased pair in the same order

    @property
    def queries(self):
        return tuple(sorted((r, i) for r, hi, lo in self.pairs for i in (hi, lo)))

    def evaluate(self, answers):
        """Return C_d / n times the weighted sum of purchased differences."""
        _answers(self.queries, answers)
        total = sum((weight * (int(answers[r, hi]) - int(answers[r, lo]))
                     for (r, hi, lo), weight in zip(self.pairs, self.coefficients, strict=True)),
                    Fraction(0))
        return WeightedResult(self.mass * total / self.n)


@dataclass(frozen=True)
class PrefixPlan(_WeightedPlan):
    """Plan produced by plan_prefix."""


def plan_prefix(scores, L, K, h, rng):
    """Plan up to h pairs at d >= K using conditional draws and a random prefix.

    Each row with unequal-score probability b_i > 0 gets one tentative
    rank pair from the product law conditioned on unequal original scores.
    A random order and independent Bernoulli(b_i) activations determine the
    purchased prefix. If all remaining eligible rows fit, purchase them with
    weights b_i and keep prior activations at weight one. If h activate first,
    use one plus the expected remaining activations divided by h for each.

    Only query plan.queries. The coefficient on a pair can exceed one.
    plan.evaluate(answers).delta uses all input rows in its denominator.
    The refinement averages over unobserved activations, so do not apply
    the ordinary paired sign test to these selected labels.
    """
    _integer(h, "h")
    rows, d = _rows(scores, L, K, rng)
    nums, den = _direct(d, L, K)
    neg = tuple(accumulate(max(-x, 0) for x in nums))
    mass = neg[-1]
    if mass <= 0 or sum(nums) != 0:
        raise ArithmeticError("Invalid signed rank masses")
    full = mass*mass
    tickets = [0]*len(rows)
    eligible = []
    for r, row in enumerate(rows):
        pair = _unequal_pair(row, _order(row, rng), nums, neg, rng)
        if pair is not None:
            hi, lo, tickets[r] = pair
            eligible.append((r, hi, lo))

    rng.shuffle(eligible)
    chosen = []
    i = 0
    remaining = sum(tickets)
    while len(chosen) < h and len(eligible)-i > h-len(chosen):
        pair = eligible[i]
        i += 1
        count = tickets[pair[0]]
        remaining -= count
        if rng.randrange(full) < count:
            chosen.append(pair)

    probabilities = tuple(Fraction(t, full) for t in tickets)
    if len(chosen) == h:
        weight = 1 + Fraction(remaining, h*full)
        selected = [(pair, weight) for pair in chosen]
    else:
        selected = [(pair, Fraction(1)) for pair in chosen]
        selected.extend((pair, probabilities[pair[0]]) for pair in eligible[i:])
    selected.sort()
    return PrefixPlan(len(rows), d, L, K, h, Fraction(mass, den), probabilities,
                      tuple(pair for pair, _ in selected),
                      tuple(weight for _, weight in selected))


@dataclass(frozen=True)
class BlockPlan(_WeightedPlan):
    """Plan produced by plan_blocks. Groups are consecutive in input order."""
    group_sizes: tuple


def plan_blocks(scores, L, K, h, rng):
    """Balanced probability-proportional-to-size sampling for K=2L, d=2L or 3L.

    Fix the input order independently of scores and labels. Each of min(n,h)
    consecutive groups buys one pair with probability proportional to b_i
    across its rows, or none if every b_i is zero. Its coefficient is the
    sum of b_i in the group. Only the selected row needs a conditional pair.
    """
    _integer(h, "h")
    rows, d = _rows(scores, L, K, rng)
    if K != 2*L or d not in (2*L, 3*L):
        raise ValueError("Blocks require K=2L and depth 2L or 3L")
    nums, den = _direct(d, L, K)
    neg = tuple(accumulate(max(-x, 0) for x in nums))
    mass = neg[-1]
    if nums[-1] != mass or sum(nums) != 0:
        raise ArithmeticError("Expected the top rank to carry all positive mass")

    # Only a negative rank strictly below the maximum score can be used.
    # Its total integer mass is known before breaking ties.
    tickets = []
    for row in rows:
        top = max(row)
        below = sum(x < top for x in row)
        tickets.append(neg[below-1] if below else 0)
    n = len(rows)
    groups = min(n, h)
    k, remainder = divmod(n, groups)
    sizes = (k,)*(groups-remainder) + (k+1,)*remainder
    start = 0
    pairs, weights = [], []
    for size in sizes:
        prefix = tuple(accumulate(tickets[start:start+size]))
        if prefix[-1]:
            r = start + _draw(prefix, rng)
            order = _order(rows[r], rng)
            low = bisect_right(neg, rng.randrange(tickets[r]))
            pairs.append((r, order[-1], order[low]))
            weights.append(Fraction(prefix[-1], mass))
        start += size
    return BlockPlan(n, d, L, K, h, Fraction(mass, den),
                     tuple(Fraction(t, mass) for t in tickets),
                     tuple(pairs), tuple(weights), sizes)


@dataclass(frozen=True)
class PilotResult:
    pilot_delta: Fraction
    future_delta: Fraction
    retained: int  # flag count, independent of pilot query randomness given scores
    depth: int  # chosen depth for the second batch
    labels: int  # actual number of individual labels purchased

    @property
    def delta(self):
        return (2*self.pilot_delta + 23*self.future_delta) / 25


@dataclass(frozen=True)
class PilotStage:
    """The first 24 slates and a score-only choice for the next 4416 draws."""
    pilot: PrefixPlan
    flags: tuple
    _future_seed: int

    @property
    def retained(self):
        return sum(self.flags)

    @property
    def depth(self):
        return 24 if self.retained > 12 else 16

    @property
    def future_rows(self):
        return 4416 // self.depth

    def finish(self, scores):
        """Plan 138 further pairs on a fresh, independent batch at self.depth."""
        future = _pilot_prefix(scores, self.future_rows, self.depth, 138, self._future_seed)
        return PilotPlan(self, future)


@dataclass(frozen=True)
class PilotPlan:
    """The second batch starts at global row 24. Candidate indices stay local."""
    stage: PilotStage
    future: PrefixPlan

    @property
    def queries(self):
        return self.stage.pilot.queries + tuple((24+r, j) for r, j in self.future.queries)

    def evaluate(self, answers):
        """Combine independent-batch estimates with fixed weights 0.08 and 0.92."""
        _answers(self.queries, answers)
        first = self.stage.pilot.evaluate({key: answers[key] for key in self.stage.pilot.queries})
        second = self.future.evaluate({(r, j): answers[24+r, j] for r, j in self.future.queries})
        return PilotResult(first.delta, second.delta, self.stage.retained,
                           self.stage.depth, len(answers))


def _pilot_prefix(scores, n, d, h, seed):
    rows = _score_rows(scores)
    if len(rows) != n or any(len(row) != d for row in rows):
        raise ValueError(f"Expected exactly {n} slates of depth {d}")
    return plan_prefix(rows, L=8, K=16, h=h, rng=Random(seed))


def plan_pilot(scores, rng):
    """Use exactly 24 depth-16 slates to plan the 8-to-16 audit.

    Reserve distinct streams for retention flags and both prefix plans.
    The flags use only pre-activation probabilities b_i. More than 12 true
    flags select future depth 24. Otherwise use 16. Call stage.finish once
    on independently generated scores at the chosen depth. Both stages
    estimate A16-A8. The choice concerns collection depth, not deployment.
    """
    _check_rng(rng)
    selector, first, second = (rng.getrandbits(256) for _ in range(3))
    pilot = _pilot_prefix(scores, 24, 16, 12, first)
    coins = Random(selector)
    flags = tuple(coins.randrange(b.denominator) < b.numerator for b in pilot.probabilities)
    return PilotStage(pilot, flags, second)


def run_pilot(generate, label, rng):
    """Call generate(n, depth) twice, then label(row, index) only for purchases.

    The caller stores candidates in generation order across both batches.
    Its sampling randomness must be independent of rng. Use plan_pilot and
    finish directly if annotation is asynchronous. The budget is 4800 scores
    and at most 300 individual binary labels. No optional stopping.
    """
    _check_rng(rng)
    if not callable(generate) or not callable(label):
        raise TypeError("Pass generate(n, depth) and label(row, index) callables")
    stage = plan_pilot(generate(24, 16), rng)
    plan = stage.finish(generate(stage.future_rows, stage.depth))
    # Fail on the first malformed response before buying any more labels.
    return plan.evaluate({key: _binary_answer(key, label(*key)) for key in plan.queries})


@dataclass(frozen=True)
class VoteResult:
    center: Fraction
    positive: int
    negative: int
    unbiased: bool  # exact direct coefficients under the sampling assumptions

    def decision(self, rng):
        """Return +1 to increase or -1 to retain. Call once for a fair tied vote."""
        _check_rng(rng)
        if self.positive == self.negative:
            return 2*rng.randrange(2)-1
        return 1 if self.positive > self.negative else -1


@dataclass(frozen=True)
class VotePlan:
    n: int
    d: int
    L: int
    K: int
    norm: Fraction  # S = sum_j |c_j|
    votes: tuple  # (original index, orientation), one entry per row
    unbiased: bool

    @property
    def queries(self):
        return tuple((r, i) for r, (i, _) in enumerate(self.votes))

    def evaluate(self, answers):
        """Report S/2 times the mean signed vote. Always check result.unbiased."""
        _answers(self.queries, answers)
        total = sum(sign*(2*int(answers[r, i])-1)
                    for r, (i, sign) in enumerate(self.votes))
        return VoteResult(self.norm * Fraction(total, 2*self.n),
                          (self.n+total)//2, (self.n-total)//2, self.unbiased)


def _vote_inputs(scores, L, K, rng, coefficients, denominator):
    rows, d = _rows(scores, L, K, rng, custom_vote=coefficients is not None)
    if d >= K and coefficients is None and denominator is None:
        nums, den = _direct(d, L, K)
    else:
        if coefficients is None or denominator is None:
            raise ValueError("Supply both coefficients and denominator for a custom vote")
        nums = _ordered(coefficients, "coefficients")
        if len(nums) != d or any(type(x) is not int for x in nums) or not any(nums):
            raise ValueError("Expected d integer coefficients, at least one nonzero")
        den = _integer(denominator, "denominator")
    exact = d >= K and tuple(Fraction(x, den) for x in nums) == rank_weights(d, L, K)
    return rows, d, nums, den, exact


def plan_votes(scores, L, K, rng, *, coefficients=None, denominator=None):
    """Query one rank per row proportional to |c|. No tied-score skipping.

    At d >= K exact coefficients are the default. To use a finite testing
    design at any depth d >= 1 supply coefficients=row['C'] in ascending
    order and denominator=row['denom']. These are integer numerators and
    their common denominator. The denominator affects the center, even
    though the decision depends only on relative weights. Check unbiased
    before interpreting the center. A testing rule can have nonzero bias
    even at depth greater than K.
    """
    rows, d, nums, den, exact = _vote_inputs(scores, L, K, rng, coefficients, denominator)
    prefix = tuple(accumulate(abs(x) for x in nums))
    votes = []
    for row in rows:
        order = _order(row, rng)
        j = _draw(prefix, rng)
        votes.append((order[j], 1 if nums[j] > 0 else -1))
    return VotePlan(len(rows), d, L, K, Fraction(prefix[-1], den), tuple(votes), exact)


@dataclass(frozen=True)
class MergedResult:
    center: Fraction
    labels: int
    unbiased: bool


@dataclass(frozen=True)
class MergedPlan:
    n: int
    d: int
    L: int
    K: int
    picks: tuple  # (row, index, signed norm), omitting zero rows
    unbiased: bool

    @property
    def queries(self):
        return tuple((r, i) for r, i, _ in self.picks)

    def evaluate(self, answers):
        _answers(self.queries, answers)
        total = sum((weight*(2*int(answers[r,i])-1)
                     for r, i, weight in self.picks), Fraction(0))
        return MergedResult(total/(2*self.n), len(self.picks), self.unbiased)


def plan_merged(scores, L, K, rng, *, coefficients=None, denominator=None):
    """Estimation with at most one label per slate, using visible ties.

    Combine signed rank coefficients inside each equal-score block, then
    sample a block proportional to the magnitude of its combined weight.
    An identically zero vector buys no label. Divide by the number of input
    rows, including any skipped rows. A merged center has the same expectation
    as the corresponding plan_votes center, with no larger second moment.
    The original majority guarantee does not apply after merging.
    """
    rows, d, nums, den, exact = _vote_inputs(scores, L, K, rng, coefficients, denominator)
    picks = []
    for r, row in enumerate(rows):
        order = _order(row, rng)
        blocks = []
        for j, i in enumerate(order):
            if j and row[i] == row[order[j-1]]:
                blocks[-1][1] += nums[j]
            else:
                # The first element of a randomly ordered block is uniform.
                blocks.append([i, nums[j]])
        prefix = tuple(accumulate(abs(w) for _, w in blocks))
        if prefix[-1]:
            i, w = blocks[_draw(prefix, rng)]
            picks.append((r, i, Fraction(prefix[-1] if w>0 else -prefix[-1], den)))
    return MergedPlan(len(rows), d, L, K, tuple(picks), exact)
