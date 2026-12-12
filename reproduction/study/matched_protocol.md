# Holding alternatives fixed

These diagnostics are exploratory. The applications and the analyses that supplied
the witnesses are already visible. There is no new search for witnesses or model
inference, and no tuning based on the 16 categorical systems.

1. At depths 8 and 64 and 500 iid question draws, take the union by configuration
of the earlier pooled certificates and the deterministic row-indexed certificates.
The latter also apply after deleting the row. Give both any reversal and both
changes at least 0.005 in absolute value. Retain both original search counts.
2. Fix the same deterministic row-indexed swaps. Assume both tables are supplied
to the test. Reveal candidate identities and their scores. Compute the exact
chance of seeing no entry with a different score. For unknown monotone scales
upper-bound the chance of no conflicting comparisons by ignoring comparisons
across visits to the same row. Count all eight-draw sequences that agree in weak
order by integer recursion. Compare to the certified word error on the very same
pair. Report 5% and 40% counts, not a ratio of separately optimized searches.
3. For estimating the 8 to 16 contrast from 500 one-label logs of depth eight,
compare zero, the previous doubling, the signed decision rule, an estimator fit
for squared loss, and the extra-information conditional-CDF estimator. The fitted
rule uses only the 119 archived configurations for fitting, with equal weights
and no intercept (complementing all labels negates the estimate). For rank means
minus one half x, rank coefficients c and target t, minimize the average of
(c.x-t)^2 + (||c||_1^2/4-(c.x)^2)/500. This is convex. Check stationarity.
A label at j with probability |c_j|/||c||_1 contributes
||c||_1 sign(c_j)(Y_j-1/2). Report mean root MSE on the 16 categorical systems.
4. Compare prefix at 16 and 24 and the published pilot to the per-configuration
better fixed prefix at the same budget. Use ratios of mean risks and report the
probability of choosing 24. Independently validate split, prefix and grouped risks
and labeling frequencies on small finite populations by exhaustive enumeration.
