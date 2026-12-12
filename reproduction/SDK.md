# Choosing and running a best-of-K evaluation

Use `evaluator.py` with Python 3.10 or newer. It uses only the standard library. Run `python3 -B -m unittest -v test_evaluator test_sdk_laws test_mixed_design` in this directory for the small deterministic tests. The mixed-depth examples use the adjacent supplement files with Python 3.11 or newer. The examples below use fixed toy inputs to demonstrate the interface. Each Python block is independent.

## What to estimate

For a random question, draw $k$ scored candidates independently and take the highest scorer, with uniform random tie breaking. Let $A_k$ be the probability that this winner is correct. The target is $\Delta=A_K-A_L$ for $1\le L<K$. A positive change favors the larger deployment budget. A value of 0.01 means one percentage point. Collection depth $d$ is the number of scored candidates in each evaluation row. It may differ from both deployment budgets.

| Situation | Interface | Risk or decision |
|---|---|---|
| One label per row, $d\ge K$ | `plan_votes` | Unbiased estimation. The common depth $K+L$ minimizes worst-case variance at fixed total scores among unbiased rank-only one-label common-depth designs, ignoring integer remainders. |
| Existing short logs, $L\le d<K$ | `plan_votes` with fixed integer weights | A forced sign decision. A design optimized for a particular separation need not predict smaller changes well. The reported center can be biased. |
| One label per row and willing to trade bias for lower worst-case MSE | `plan_votes` with a supplied coefficient vector, then multiply the center by its shrinkage | The fixed-depth guarantee is minimax among procedures whose rank choices and affine coefficients precede all labels. |
| Doubling 8 to 16 with 4,800 scores and at most 300 labels | `plan_double` in `mixed_design.py` | The two-depth design supports unbiased estimation and a sign decision. The eight-depth design gives lower worst-case RMSE. |
| Need a fixed-sample sign test or a conservative depth choice | `plan_pairs` | Unbiased raw paired estimate and exact conditional sign test. With the same score and pair caps, moving from $d=K$ to $K+L$ cannot increase raw variance when both divide the score budget. |
| Can use the full pair cap and want lower variance at a fixed depth | `plan_prefix` | Averages over unused retention coins. MSE cannot exceed raw paired MSE at that depth, though more labels may be purchased. The raw comparison across depths need not carry over. |
| Want a fixed partition with at most one purchase per group | `plan_blocks` | For doubling at depths $2L$ or $3L$, sample in proportion to retention probability within each group. At either depth the variance is at most twice the raw variance there. With a common score budget divisible by both depths and the same cap, grouped variance at $3L$ is at most twice that at $2L$. A group without eligible rows leaves a slot unused. |
| Can decide collection depth after a score-only first batch | `plan_pilot` or `run_pilot` | A fixed exploratory policy for $A_{16}-A_8$. It spends part of the budget to choose between future depths 16 and 24. It has no guarantee of beating either fixed prefix design. |

A smaller mean squared error (MSE) does not imply a lower probability of choosing the wrong budget. For a forced decision with zero switching cost, expected opportunity loss is $|\Delta|$ times that error probability. An adoption threshold such as a minimum gain or a per-answer cost changes the decision problem. The sign test here concerns zero change only.

## Input and annotation rules

- Use one independently sampled question per row from the same population throughout. Within a row, use conditionally iid candidates and a fixed, individual scoring rule. Keep repeated draws as separate occurrences. Generate scores before requesting any labels. Preserve the original score values, including ties.
- For a fixed depth, pass ordered rows of equal positive length, with finite, mutually comparable Python scores. Use ordered sequences or iterators for the outer collection, each row and any coefficient vector. A dictionary iterates over its keys and a set can lose duplicates. Convert keyed scores to a list in the original candidate order first. For mixed depths, follow the row lengths from `depth_schedule` exactly. Supported types are `int`, `float`, `Fraction` and `Decimal`. Higher is better. The SDK breaks ties with independent random priorities implemented by shuffling before a stable increasing sort. Equality of original scores determines whether a pair can be skipped.
- Prespecify the method, coefficient rule, number of rows, caps and independent seed before inspecting scores or labels. For a pilot, fix the entire selection rule in advance. Pass a `random.Random` instance independent of candidate generation. Keep the plan, Python version, scores, seed, row order and the mapping from candidate positions to actual responses. Do not redraw a plan based on the selected positions or labels.
- `plan.queries` contains **zero-based** `(row, original_candidate_index)` keys. Give raters the requested items without scores, orientations or weights. If the index order reveals rank, randomize presentation separately and map answers back to the original keys. Return a mapping with exactly those keys and Python `0`, `1`, `False` or `True` labels. Missing responses need a separate missing-data policy. Do not silently drop a purchase.
- For paired designs, $h$ is a positive integer and counts **pairs**. The cap of $2h$ individual labels applies to one plan. The SDK does not track spending across repeated calls. For votes, each input row costs one label. If there are no purchases, pass `{}` and the paired estimate is zero. Zero purchases provide no directional evidence. Values returned as `Fraction` can be converted with `float` for display.

## One label per row

For $d\ge K$, `rank_weights(d, L, K)` returns the exact coefficients in increasing score rank, with rank $d$ the winner. For rank $j=1,\ldots,d$,

$$
c_j=\frac{\binom{j-1}{K-1}}{\binom dK}
   -\frac{\binom{j-1}{L-1}}{\binom dL}.
$$

With $S=\sum_j|c_j|$, the plan samples one rank with probability $|c_j|/S$ and records its orientation. The vote is $\operatorname{sign}(c_j)(2Y-1)$. The center is $S/2$ times the average vote, and the majority decision is $+1$ for increasing and $-1$ for retaining. Call `decision` once with fresh randomness for a fair majority tie.

```python
from random import Random
from evaluator import plan_votes, rank_weights

rows = [[3, 2, 1], [1, 5, 1]]
truth = [[1, 0, 0], [0, 1, 0]]
print(rank_weights(3, 1, 2))
plan = plan_votes(rows, L=1, K=2, rng=Random(1))
result = plan.evaluate({(r, i): truth[r][i] for r, i in plan.queries})
print(result.center, result.unbiased, result.decision(Random(2)))
```

Short logs require one fixed coefficient vector and its positive common denominator. The following small vector illustrates the file convention. For a released design use the matching row's `C` and `denom`, checking its $d$ (stored as `m`), $L$, $K$ and number of logs $n$. The denominator matters for the center. A shallow vote cannot certify positive gain without controlling the approximation residual and sampling error.

```python
from random import Random
from evaluator import plan_votes

plan = plan_votes([[1, 2], [2, 1]], L=2, K=3, rng=Random(3),
                  coefficients=[-1, 1], denominator=2)
result = plan.evaluate({key: 1 for key in plan.queries})
print(result.center, result.unbiased, result.decision(Random(4)))
```

### A finite decision with deeper logs

The default weights for $d≥K$ estimate the contrast without bias. To target the direction under a specific finite budget, pass an explicit vote vector even when the collection depth exceeds the deployment budget. With 4,800 draws in 192 independent rows of depth 25, the supplied certificate controls the probability of choosing the wrong sign at 5% whenever the change is at least 3.857 percentage points in either direction. The result comes from a worst-case calculation. Smaller changes can be much harder. The center returned here can have bias.

```python
import json
from pathlib import Path
from random import Random
from evaluator import plan_votes

designs = json.loads(Path('tables/finite/common_certificates.json').read_text())
row = next(x for x in designs['designs'] if x['tag'] == 'depth' and x['d'] == 25)
assert (row['n'], row['L'], row['K']) == (192, 8, 16)
scores = [range(25) for _ in range(192)]  # toy input
plan = plan_votes(scores, 8, 16, Random(5), coefficients=row['C'], denominator=row['denom'])
assert len(plan.queries) == 192 and not plan.unbiased
```

### Minimax affine estimation at a common depth

For $A_{16}-A_8$ with 4,800 scored candidates, the minimum worst-case root mean squared error (RMSE) among common-depth nonadaptive affine procedures is 2.1631 percentage points at depth 26. The following certified rule uses 184 labels and leaves 16 generation slots unspent. Its worst-case RMSE is below 2.16310 points. This is a bound on expected squared loss in root units. It gives no coverage guarantee for a specific estimate. Nonlinear estimates can have smaller maximum risk. The short-log vector in the same file has `tag == 'short'` and uses 500 rows of depth eight.

```python
import json
from fractions import Fraction
from pathlib import Path
from random import Random
from evaluator import plan_votes

designs = json.loads(Path('tables/affine/affine_certificates.json').read_text())
row = next(x for x in designs['designs'] if x['tag'] == 'depth' and x['d'] == 26)
assert (row['n'], row['L'], row['K']) == (184, 8, 16)
scores = [range(26) for _ in range(184)]  # toy input
plan = plan_votes(scores, 8, 16, Random(6), coefficients=row['C'], denominator=row['denom'])
assert len(plan.queries) == 184
result = plan.evaluate({(i, j): int(j > 20) for i, j in plan.queries})
estimate = Fraction(row['alpha']) * result.center
print(float(estimate))
```

### Two depths for an unbiased estimate or decision

For an increase from 8 to 16, use 104 rows of depth 15 and 135 of depth 24. Collect all 4,800 scores and query one label per row. This design gives the same weight to each signed vote across the two groups. The contrast estimate equals the vote sum divided by 717. Its worst-case variance is $1/2151$. Multiplication by $\sqrt{239}/(1+\sqrt{239})$ reduces worst-case RMSE to 2.02516 percentage points and introduces bias. For the sign decision, take a majority of the 239 signed votes. Its worst error is below 4.990% if the change in either direction is at least 3.535 percentage points. This separation refers to the unknown population change. Decide by the sign of the vote sum.

```python
from random import Random
from mixed_design import depth_schedule, plan_double

depths = depth_schedule("two")
scores = [list(range(d)) for d in depths]  # replace with independent slates
plan = plan_double(scores, Random(10), method="two")
assert sum(depths) == 4800 and len(plan.queries) == 239
answers = {(r, j): int(j == depths[r]-1) for r, j in plan.queries}
out = plan.evaluate(answers)
print(out.delta, out.shrunk, out.decision())
```

The 3.535-point guarantee is uniform over populations in the rank model. Even at a gap of 3.624 points, no rule using one label per independent row and a single common depth can guarantee 5% error with 4,800 scores. This includes choosing the common depth at random before collecting data. See `check_direction.py` for the lower bound. The guarantee concerns repeated evaluations at a stated population separation. An observed estimate of that size does not certify the sign.

### Eight depths for estimation

With the same 239 labels, the following fixed schedule has worst-case RMSE at most 1.91961 points. This is within 0.43% in RMSE of the best possible nonadaptive affine one-label design, including mixtures. It is also within 7.5% in RMSE of the best rank-only procedure with at most one label per row, even allowing adaptive depths, adaptive rank choices, early stopping and nonlinear estimation. Each row closes at the label request. See `check_unrestricted.py` for the latter comparison.

The planner loads the rational coefficients and group shrinkage factors from `tables/mixed/mixed_certificates.json` and checks its checksum. The final estimate sums the scaled centers across the eight groups. Its sign has no decision guarantee here.

```python
from random import Random
from mixed_design import depth_schedule, plan_double

depths = depth_schedule("eight")
scores = [list(range(d)) for d in depths]  # each row uses its own depth
plan = plan_double(scores, Random(12), method="eight")
assert sum(depths) == 4800 and len(plan.queries) == 239
answers = {(r, j): int(j == depths[r]-1) for r, j in plan.queries}
print(float(plan.evaluate(answers).delta))
```

For either schedule, decide on the method before generating rows. Every row must have its own independent question draw from the same population, even when the depth changes. A query uses the global zero-based row and the original candidate index. Save `plan.queries` and the plan itself before annotation. Collect exactly those labels. Changing the number of rows, sorting questions by difficulty or reusing shallow rows as prefixes of deeper ones can invalidate the guarantees. A component at depth seven is allowed. It contributes to the joint estimate and has no separate interpretation as the change from eight to sixteen.

### Save labels when scores tie

A tie means exact numerical equality in the original scores. With `merge=True`, each row gets its own signed weights. The sampler sums the coefficients over each equal-score block, chooses a block proportionally to its absolute sum and chooses a uniform member within it. A zero vector needs no query. This option works for both schedules. The two-depth estimate stays unbiased before shrinkage, and the eight-depth estimate already incorporates its own shrinkage. Merging preserves the expectation of the original estimate at each depth and can only reduce its variance. It changes the vote distribution, so merged plans expose no majority decision.

For the two-depth schedule, `omit="top"` with `merge=True` also removes short contributions at the winning score and applies the matching correction to each deep score block. This permits skipping a whole slate if at least five of its 15 candidates or at least seventeen of its 24 candidates share the top score. For instance, the synthetic example below has some completely tied slates.

```python
from random import Random
from mixed_design import depth_schedule, plan_double

sizes = depth_schedule("two")
scores = [[0]*d if i % 3 == 0 else list(range(d)) for i, d in enumerate(sizes)]
plan = plan_double(scores, Random(151), method="two", merge=True, omit="top")
assert len(plan.queries) == 159
answers = {(r, j): int(scores[r][j] >= 12) for r, j in plan.queries}
result = plan.evaluate(answers)
assert result.unbiased and result.labels == 159
print(float(result.delta), result.shrunk, result.labels)
```

The result's `delta` is an exact fraction representing the unshrunk estimate. Its `shrunk` value is a float with a distribution-free worst-case RMSE below 2.05434 percentage points. A law with mass 5/6 at the bottom score, the remaining mass continuous above it and independent fair labels yields at least 2.03924 points. This correction can raise variance on some laws. Choose the method in advance, keep all rows and never replace skipped slates. The example labels demonstrate the call only. The risk guarantee assumes independent slates from the same population at both depths. The exploratory `omit="constant"` option transfers a rank unless all 15 scores agree, with its own matching deep correction. Both options require `method="two"` and `merge=True`.

If credible prior information suggests small effects, a different prespecified multiplier can be applied to `result.delta`. The manuscript gives an upper bound for a restricted range of effects. The exploratory control `float(result.delta) / 2` gives up the 2.05434-point guarantee and can introduce 12.5 points of bias. Changing the multiplier after reading evaluation labels changes the analysis. The eight-depth estimate already includes its own shrinkage.

### Other deployment budgets

The function `equal_votes(K, L, scores, labels)` uses third-highest ranks to provide an exact unbiased design when the generation budget is at least $K+L$. The optional argument `two=True` limits it to two depths. This construction optimizes the number of equal votes within one cumulative rounding rule. The specialized schedules above can be better. Run `python3 -B allocation.py 16 8 1/16 --scores 4800` to inspect the common-depth limiting constant, a strict-improvement construction and rounded finite designs. The input fraction is $B/G$, capped at one. Use exact fractions. For small caps the simple asymptotic construction can cost more variance after rounding. The finite check reports actual variances. The code uses exact arithmetic and works best with moderate depths.

```python
from allocation import equal_votes, objective
from evaluator import plan_votes
from math import lcm, sqrt
from random import Random

K, L = 16, 8
menu = equal_votes(K, L, scores=4800, labels=300)
N = sum(n for n, z in menu.values())
assert N == 246 and sum(d*n for d, (n, z) in menu.items()) == 4784
rng = Random(42)
plans = {}
for d, (n, z) in menu.items():
    scores = [list(range(d)) for _ in range(n)]  # independent rows in practice
    den = lcm(*(x.denominator for x in z))
    plans[d] = plan_votes(scores, L, K, rng,
                          coefficients=[int(x*den) for x in z], denominator=den)
keys = [(d, r, i) for d, plan in plans.items() for r, i in plan.queries]
assert len(keys) == N
answers = {(d, r, i): int(i % 2 == 0) for d, r, i in keys}  # replace with annotations
estimate = sum(plan.evaluate({(r, i): answers[d, r, i]
                              for r, i in plan.queries}).center
               for d, plan in plans.items())
print(float(estimate), float(estimate)*sqrt(N)/(1+sqrt(N)))
print("worst-case unbiased variance", float(objective(menu)/4))
```

Row numbers restart within each depth. Keep the depth in the label key. The custom coefficient flag for a single component can be false. Only the sum of all centers estimates $A_K-A_L$ without bias. The second printed estimate uses the equal-vote shrinkage factor. The example uses labels chosen to exercise the interface. For these exact 246 unmerged votes, a majority with a fair random tie has error below 5% for absolute changes of at least 3.49 percentage points, as checked by `check_third.py`. The 239-vote guarantee is separate. Neither guarantee applies to merged votes, to nonzero decision thresholds or to arbitrary arguments of `equal_votes`.

### How much would optimizing the allocation help?

For planning over a large number of rows, `rates(K, L, b)` in `check_rates.py` gives feasible rational rates and bounds on the optimal continuous objective. The argument `b` is the ratio of label to score budgets, capped at one. The comparison fixes the largest depth at $D=K+L$ and the total absolute coefficient mass at $s_D=2(K-L)/D$. Appendix F of the main paper (Corollary 8 of the extended edition) proves that the winner at depth $D$ and third-highest ranks across depths suffice in this class. When $bD\ge1$, dividing by $Ds_D^2$ gives the ratio to the best common-depth limit.

```python
from fractions import Fraction
from check_rates import rates
from allocation import objective

K, L, b = 16, 8, Fraction(1, 16)
lo, hi, groups, trial_price = rates(K, L, b)
D = K + L
unit = Fraction(4*(K-L)**2, D)
assert sum(d*w for d, (w, z) in groups.items()) <= 1
assert sum(w for w, z in groups.values()) <= b
assert lo <= objective(groups) == hi
print(float(lo/unit), float(hi/unit))  # both about 0.79399031
```

Each `groups[d]` contains a rate in rows per score and a signed vector of rank coefficients. The rates need not be integer multiples of the inverse score budget. For an evaluation with finite hard caps, use an integer schedule such as `equal_votes` above. The 0.79399031 ratio concerns the limit as the score budget increases with the two policy sizes fixed.

### Merge an arbitrary signed rank estimate

```python
from random import Random
from evaluator import plan_merged

scores = [[1, 1, 1, 1], [0, 1, 2, 3], [1, 2, 2, 2]]
plan = plan_merged(scores, 2, 4, Random(71))
assert len(plan.queries) == 1 and plan.queries[0][0] == 1
result = plan.evaluate({k: 1 for k in plan.queries})
print(result.center, result.labels, result.unbiased)
```

`plan_merged` uses the direct coefficients when they exist. Custom integer coefficients and a denominator are accepted as for `plan_votes`. A zero row contributes zero to the numerator and remains in the denominator. Supply exactly the keys in `plan.queries` even when no keys are present.

## Raw paired estimator and sign test

For doubling ($K=2L$), `plan_pairs` implements the paper’s **split** rule at depths $2L$ and $3L$. It draws ranks directly. This gives the same distribution as randomly partitioning a slate into two or three groups of size $L$ and comparing the highest and lowest group winners. A fixed partition of the same observed row can select different candidates.

For $d\ge K$, each side has mass $C=S/2$. Independently draw one positive rank with probability $c_j^+/C$ and one negative rank with probability $c_j^-/C$, where $c_j^-=\max(-c_j,0)$. Discard equal-score endpoints. From $N$ surviving pairs in $n$ rows buy $H=\min(N,h)$ uniformly without replacement. Multiply the average purchased difference $Y_+-Y_-$ by $CN/n$.

```python
from random import Random
from evaluator import plan_pairs

plan = plan_pairs([[20, 5], [1, 3], [7, 7]], L=1, K=2, h=2, rng=Random(5))
result = plan.evaluate({(0, 0): 1, (0, 1): 0, (1, 0): 0, (1, 1): 1})
print(plan.retained, result.delta, result.discordant, result.p_value())
# 2 1/3 2 1/2
```

**Only the raw `plan_pairs` result supplies the conditional sign test.** Under $\Delta=0$ and iid rows, conditional on the number of purchased pairs with differing labels, the number favoring $K$ is binomial with probability one half. The test does not condition on the specific scores or questions. With no discordances it returns 1. The default is two-sided. Prespecify `"greater"` or `"less"` for a one-sided test. This fixed-sample test does not cover optional stopping, repeated searches or post-selection. Do not transfer it to prefix, block, pilot or vote outputs.

## Prefix and balanced blocks

For each row $i$, $b_i$ is the probability that the raw rank pair would have **different scores**. It is computed before selecting a pair from the conditional law. Eligibility means $b_i>0$. Activation means a Bernoulli draw with probability $b_i$ succeeded. A discordance refers to differing **labels**. These three quantities need not agree.

Both weighted plans expose `probabilities` in original row order, `pairs` as purchased triples `(row, higher_index, lower_index)`, `coefficients` aligned with those triples, and `mass` equal to $C$. Each estimates $C\sum_i w_i(Y_{i,+}-Y_{i,-})/n$ over purchased pairs. Coefficients can exceed one.

**Prefix.** With $M$ eligible rows, this plan always purchases $\min(h,M)$ pairs. Shuffle eligible rows uniformly. Activate in order until either the remaining rows fit the unused cap or the cap fills. If they fit, retain earlier activations with unit weight and all remaining rows with their own $b_i$. On filling the cap first, give each purchased pair weight $1+\sum_{\text{unprocessed}}b_i/h$.

```python
from random import Random
from evaluator import plan_prefix

rows = [[0, 1, 1], [0, 1, 2], [5, 5, 5]]
plan = plan_prefix(rows, L=1, K=3, h=2, rng=Random(6))
print(plan.probabilities, plan.coefficients)
print(plan.evaluate({(r, i): int(rows[r][i] > 0) for r, i in plan.queries}).delta)
```

**Balanced blocks.** For $K=2L$ and $d=2L$ or $3L$, partition all input rows into $\min(n,h)$ consecutive groups whose sizes differ by at most one, smaller groups first. Fix input order before seeing scores. If $B=\sum_{i\in\text{group}} b_i>0$, choose row $i$ with probability $b_i/B$, draw one pair conditional on unequal scores, and use weight $B$. A zero-mass group buys nothing. No slots move between groups. The conditional expected contribution of each group before dividing by $n$ is the sum of its rows' contributions under the raw comparison.

```python
from random import Random
from evaluator import plan_blocks

rows = [[2]*4, [1, 2, 2, 2], [0, 1, 2, 2], [2]*4, [2]*4]
plan = plan_blocks(rows, L=2, K=4, h=2, rng=Random(7))
print(plan.group_sizes, len(plan.queries))  # (2, 3) 2
result = plan.evaluate({(r, i): int(rows[r][i] == 2) for r, i in plan.queries})
print(result.delta)  # 1/30
```

## Fixed score-only pilot for 8 versus 16

`plan_pilot` implements the paper’s **prefix pilot** for depths 16 and 24. The separate split pilot for depths 24 and 32 is outside this interface. Both batches still estimate $A_{16}-A_8$. Start with exactly 24 depth-16 rows and plan a prefix estimate with 12 pair slots. Separately draw one flag per row with probability $b_i$. The flag stream and both prefix streams use three separately seeded generators from the supplied RNG. The selection count is `stage.retained`, the sum of `stage.flags`. It is independent of the first prefix randomization given the scores. Never substitute a count of labeled pairs or discordances.

| Pilot flags | Next depth | Fresh rows | Future pair slots |
|---|---:|---:|---:|
| 0 through 12 | 16 | 276 | 138 |
| 13 through 24 | 24 | 184 | 138 |

The two batches spend $384+4416=4800$ scores and at most $2(12+138)=300$ labels. Unused pilot label slots expire. Combine the prefix estimates using the fixed weights $0.08$ and $0.92$, regardless of actual labels purchased. Generate the second batch independently from the same target population after choosing the depth. Reusing the first batch, selecting on pilot labels or supplying prefiltered rows invalidates the design.

For asynchronous annotation, make both plans before sending any queries. Call `stage.finish` once. Use the combined `plan.queries` and `plan.evaluate`. Their second-batch keys start at global row 24. The standalone `plan.future` uses local row numbers starting at zero. The index within each row always starts at zero.

```python
from random import Random
from evaluator import plan_pilot

pilot_rows = [list(range(16)) for _ in range(24)]
stage = plan_pilot(pilot_rows, Random(8))
print(stage.retained, stage.depth, stage.future_rows)  # 24 24 184
future_rows = [list(range(stage.depth)) for _ in range(stage.future_rows)]
plan = stage.finish(future_rows)
rows = pilot_rows + future_rows
answers = {(r, j): int(rows[r][j] == max(rows[r])) for r, j in plan.queries}
result = plan.evaluate(answers)
print(result.pilot_delta, result.future_delta, result.delta, result.labels)
```

For synchronous use, `run_pilot` calls `generate(n, depth)` twice and then calls `label(row, index)` once per purchased item. Store the candidate records in order across both calls. An invalid label stops the callback loop immediately. For paid annotation, save a plan and each response using the asynchronous interface so a retry does not repeat purchases. Use separate randomness for real candidate generation. This fixed fixture exercises the boundary of 12 flags.

```python
from random import Random
from evaluator import run_pilot

saved = []
def generate(n, depth):
    rows = [list(range(depth)) for _ in range(n)]
    if not saved:
        rows[:12] = [[0]*depth for _ in range(12)]
    saved.extend(rows)
    return rows

def label(row, index):
    return int(saved[row][index] == max(saved[row]))

result = run_pilot(generate, label, Random(9))
print(result.retained, result.depth, result.labels, result.delta)
# 12 16 300 12/25
```

These fixtures test data flow. They are not evidence of accuracy on a task. Keep the pilot as a prespecified heuristic and report both realized label use and the chosen depth.
