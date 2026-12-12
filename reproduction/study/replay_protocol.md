# Evaluation protocol for archived verifier decisions

The designs and input validation are complete. The following choices are fixed before computing large-budget performance. This is a timestamped design record in the experiment source. It has no third-party registration.

## Population

The target is the uniform distribution over the archived rows of one public answer panel and, conditional on a row, independent uniform draws with replacement from its 100 answer positions. Every trial draws a fresh row index. Use the supplied binary correctness bit and the original score direction, higher wins. Tied scores are broken by fresh independent continuous priorities. Duplicates are retained as empirical weights. Repeat after keeping one copy of each normalized instruction. An alternative without-replacement target is a sensitivity analysis only.

The primary set is the 19 complete score fields shared by all seven panels crossed with the five multiple-choice panels. The two panels with mathematical answers enter a separate check due to mismatches between extraction and labels. Include all additional uncombined scorer fields in the full audit. Do not use the withdrawn GPQA 70B data. Do not interpret question, generator or scorer columns as independent replications. In particular, three reducers of the same process reward model are different policies. Report fixed-panel summaries with equal cell weights and a breakdown by panel.

## Estimand and comparisons

Use 8 draws, target 16, incumbent 8 and 500 independent one-label logs as the primary deployment decision. Compute the expected opportunity loss, the absolute true change times the chance of the wrong choice, in accuracy points. Retain both signs, literal ties included with zero loss. Also report the number of changes large enough for the distribution-free 5 percent guarantee, the sign and magnitude of changes, average risk and losses for harmful and beneficial increases separately. Compute the complete 117-point grid without changing any method. Report doubling at all log depths, 8 to 64, and 8 to 16 at increased label counts as explicit checks.

Compare to always increasing or always retaining the budget, a randomized vote on the top rank versus the next rank, a vote using the signed weights for best-of-m minus best-of-half-m, and a quadratic continuation through the last three dyadic budgets on a log scale. For smaller incumbents also compare directly to m versus that incumbent. Apply the same rank sampler, one binary label, and fair-tie majority to every nonconstant test. Compare to the design on an independent new set of depth-K logs at the same *generation* count. This changes the data collection protocol and requires new generation, even if the shallow logs already exist.

The true curve, rank means and error probabilities can be integrated on each categorical model. The main analysis therefore averages over the random log and query design analytically. In an independent check, simulate raw candidate indices, tied ranks, the single-label query and majority votes, and check agreement with the analytic formulas. Compare no outcomes to tune the fixed minimax design. Keep all post-analysis changes or new predictors exploratory and report losses even for the favorable direction.
