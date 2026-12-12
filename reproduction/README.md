# Can Short Rankings Predict Best-of-K?

This supplement contains numerical summaries of the finite distributions, proposed alternatives, numerical certificates and analysis code for **Can Short Rankings Predict Best-of-K? Sharp Limits and Evaluation Design**. It also includes a small library for planning a new evaluation before buying labels.

## Inspect the proofs without a scientific Python installation

From the unpacked directory, run the following with Python 3.11 or newer.

```sh
python3 -B quickcheck.py
```

The command verifies the SHA-256 index and runs the evaluation library tests. It checks the alternating construction through depth twelve, the GPQA example, 476 pointwise intervals, the vote designs, the fixed-depth comparisons and the likelihood test for the last GPQA pair. It also checks the balanced and tie-adjusted rules and a small enumeration of the conditional estimators. These checks need only the standard library. The index detects changes relative to this copy. It provides no authentication of the publisher.

### Checks for one label per ranking

| What the calculation covers | Command or file |
|---|---|
| Bounded normal mean comparison and interval covers (Lemma 7 in Appendix C of the main paper, Lemma 19 in the extended edition) | `python3 -B check_factor.py` |
| Directional error if a common depth is chosen once at random, with 4,800 scores and even without a label cap | `python3 -B check_direction.py --verbose` |
| The corresponding squared-error bound using a different prior | `python3 -B check_once.py --self-test` |
| The adaptive lower bound and both RMSE ratios for the eight-depth schedule | `python3 -B check_unrestricted.py tables/mixed/mixed_certificates.json` |
| Upper bound for the eight-depth design and lower bound for affine estimates | `python3 -B check_price.py tables/mixed/mixed_certificates.json --csv tables/mixed/mixed.csv` |
| Polynomial smoothing, the exceptional dual and examples of strict improvement | `python3 -B allocation.py --self-test` |
| Optimal allocation within the stated representation class (Appendix F of the main paper, Corollary 8 of the extended edition) | `python3 -B check_rates.py --self-test` |

In the verbose direction check the columns give depth, number of observations, integer center, integer radius and a lower bound on the Bayes error. The row at 85 covers all larger depths. The two integration checks use outward error bounds. The underlying analytical reductions and the general asymptotic theorem are proved in the paper.

For a price calculation at fixed policy sizes, try `python3 -B check_rates.py 16 8 1/16`. This gives rational bounds on the continuous objective and on the feasible rates in slates per score. It requires an exact representation at depths at most $D=K+L$ with total coefficient norm $s_D$. The finite 239-label and 246-label designs have separate certificates.

**Main paper, Table 2.** In `tables/shrink/shrinkage.csv`, select `setting=mult10` (multiplier 0.5) and read `mse` in units of $10^{-5}$. The last three rows use `direct24`, `two_raw` and `adjusted`, respectively. All three merge ties. Only `adjusted` moves mass between depths as in equation (14). Run `python3 -B check_omission.py tables/top/top_certificate.json` to verify the separate RMSE bounds for that adjustment at the prescribed shrinkage in Appendix H and Proposition 10 of the extended edition. The original 239 votes in Theorem 6 of the main paper retain their own RMSE and testing guarantees.

To see just the pooled GPQA example and its common word counts, use

```sh
python3 -IB study/check_word.py inputs/collision/witness.json --words
```

It checks the candidate reassignment, the 247-dimensional correction, all 256 ranked bit-string probabilities and both directions of change. The integer correction proves the existence of exact feasible mixture weights within a stated radius of the stored centers. The mixture permits different score assignments for hidden subtypes of one visible question. The row-indexed and recognizable-ID results use different, deterministic alternatives.

## Recompute the numerical results

The [driver guide](DRIVER.md) explains how to rebuild the local inputs from the CodeRM archive, pinned annotations and the ARC-Challenge and OpenBookQA test splits. The public checks above do not require these files. Rebuilding the four QA archives combines locally supplied answer keys with the recorded model outputs. No repeated inference is needed.

After input preparation, the CPU driver recomputes 27 stages offline. It reuses the pooled proposals, verifies them and reruns the deterministic searches. The reference environment used Python 3.14.4, NumPy 2.4.6, SciPy 1.18.1, PyArrow 26.0.1 and GCC 15.2.0 on Linux.

The comparison checks output sets, CSV headers, row order, values, JSON structures and array digests. The auxiliary ledger covers the four QA archives and two intermediate products. The checks accept a different ZIP encoding only when every uncompressed array matches. CSV comparisons use relative tolerance 1e-10 or absolute tolerance 1e-13 on floating-point values. Integer pairs and rational certificate strings must agree exactly. Solver differences can change JSON proposals. The independent certificate checks use the original proposals.

## Find a result

| Question | Data or check |
|---|---|
| Can all short word probabilities coincide? | `study/ordered_exact.py`, `inputs/designs/words.json` |
| Which directions follow from eight exact means? | `inputs/point/pointwise.csv`, `check_curves.py` |
| Which search witnesses have an exact correction? | `inputs/words/witnesses/`, `inputs/identity/witness_check.csv` |
| Which pairs reverse for 500 logs? | `tables/matched/matched.csv` with per-configuration keys |
| How much do candidate identity and repeated visits help on those pairs? | `tables/visits/order_all_visits.csv` and `inputs/identity/deterministic/` |
| What can a fresh search hide under numerical scores? | `inputs/collision/collision_cells.csv` |
| How large a change is detectable from one queried rank? | `tables/blocks/thresholds.csv`, `inputs/controls/vote_brackets.csv`, `check_votes.py` |
| Which depth minimizes the finite testing margin? | `tables/finite/common_depth.csv`, `check_depths.py` |
| How does estimation change with depth and ties? | `tables/depth/`, `tables/blocks/`, `tables/sharp/`, `tables/grouped/` |
| Which common depth minimizes the nonadaptive affine RMSE? | `tables/affine/affine.csv`, `check_affine.py` |
| What do ties and visible score levels disclose? | `tables/disclosure/`, `tables/likelihood/`, `check_likelihood.py` |
| How much can mixed depths save? | `check_mixture.py`, `check_adaptive.py`, `check_once.py`, `allocation.py`, `tables/mixed/`, `check_price.py` |
| How do the schedules perform on all 135 finite populations? | `tables/mixeval/`, `tables/merged/`, `tables/top/` |
| What if we apply the general 246-vote construction, buy pairs or charge for switching? | `tables/third/`, `check_third.py` |
| What changes with matched shrinkage and zero deployment cost? | `tables/shrink/shrinkage.csv`, `tables/shrink/regret.csv` |
| What if the coefficients sum to zero separately by depth? | `tables/cancel/`, `check_balance.py` |
| Can we leave tied winners unlabeled? | `tables/skip/`, `tables/top/`, `check_omission.py` |
| Does changing the pair cap or question weights matter? | `tables/prefix/` |
| How do decision costs and label caps matter? | `inputs/controls/enhanced_cells.csv`, `tables/matched/pilot_comparison.csv` |
| How do the 16 new categorical systems behave? | `inputs/logits/prospective_curves.csv`, `tables/matched/fresh_matched.csv` |

Counts of successful searches are lower bounds. The first set of finite decision proposals in `inputs/point/vote_certificates.json` was superseded by the two-endpoint certificates in `inputs/controls/certified_votes.json`. Use the latter for the paper's vote results. The empirical error and risk columns integrate hypothetical sampling from fixed laws. They do not quantify inference-time uncertainty outside those laws.

## Use the estimators

Read [SDK.md](SDK.md) and see `evaluator.py` and `mixed_design.py`. This standard-library code creates a plan from scores, requests only the planned candidate labels and reports a contrast or a decision. Use an independent random seed. Choosing a method after seeing evaluation labels changes the statistical guarantee. There is no external annotation service in this release.

## Categorical analysis provenance

`prospective_before.py` preserves the analysis source in the pre-inference snapshot. Inspect it against `study/prospective_analysis.py`. The added lines bound a floating-point CDF and guard against larger excursions. Both versions use the same menu in `study/controls.py`. The prefix estimator was one of five options in the menu. The snapshot does not establish an external preregistration or a unique primary conditional estimator. The common-depth and mixed-depth estimation analyses and the sensitivity checks were developed separately.

## Figures and sources

The six plot scripts under `figs/` read compact plotting tables there. With Matplotlib and NumPy installed, run `python3 -B figs/ambiguity.py`, `python3 -B figs/witness.py`, `python3 -B figs/ballot.py`, `python3 -B figs/objectives.py`, `python3 -B figs/transfer.py` and `python3 -B figs/depth.py` to generate the vector figures. The reference graphics used Matplotlib 3.11.2.

The input manifests `study/sources.json`, `study/code_sources.json` and `study/prospective_sources.json` give source locations, revisions and digests. See the paper for attribution and the individual sources for access conditions. The Weaver arrays encode each score by its ordered level within a row. This retains order, ties and position identity. The two fixed score tables share the same multiset of levels in each row, so the common within-row encoding preserves both the score-only and score-plus-identity comparison. Gaps introduced in a single-ID change are represented by intervening levels. Original and compact ledgers are both included. No generated code is executed. No weights, problem statements, answer text or private credentials are included.
