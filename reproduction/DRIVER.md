# Reproducing the numerical studies

Run commands in this guide from the `reproduction/` directory. For the standard-library certificates, run `python3 -B quickcheck.py` directly. No data preparation is needed for that command.

## Prepare the local inputs

Use Python 3.11 or later with NumPy, SciPy and PyArrow from `requirements.txt`. The full replay also needs a C++17 compiler named `c++` with signed 128-bit integer support. It does not need a GPU or model weights. Keep all downloaded inputs outside the repository.

1. Obtain `output.tar.gz` from the [CodeRM authors](https://github.com/RUCKBReasoning/CodeRM) under the applicable terms. Save the compressed file at `../../sources/output.tar.gz`. The [source record](study/code_sources.json) pins the archive digest and the annotations.
2. Run one of the preparation commands below. Each writes to a **new directory outside the repository**. The script verifies data before making the output available. It reads recorded execution outcomes without executing candidate code.
3. Keep `../../local-inputs/` private. It contains `code/` with 24 local panels and `logits/` with four reconstructed archives. The source records and [QA revisions](study/prospective_sources.json) let readers obtain the same inputs independently.

For automatic retrieval of the two test splits and the twelve annotation files, explicitly enable downloads. The CodeRM archive is always supplied locally.

```sh
python3 -B prepare_inputs.py --coderm ../../sources/output.tar.gz \
  --allow-download --out ../../local-inputs
```

For fully offline preparation, use the compact annotation JSON files described below along with the two pinned Parquet files. The paths beneath the QA root are `ARC/ARC-Challenge/test-00000-of-00001.parquet` and `OpenBook/main/test-00000-of-00001.parquet`. The two manifests above give the exact revisions and checksums.

```sh
python3 -B prepare_inputs.py --coderm ../../sources/output.tar.gz \
  --labels ../../sources/coderm-labels --qa-root ../../sources/qa \
  --out ../../local-inputs
```

For a QA-only run, use `python3 -B prepare_inputs.py --qa-only --allow-download --out ../../qa-inputs` and select `fresh --bundled --local-inputs ../../qa-inputs` in the driver. Replacing `--allow-download` with `--qa-root ../../sources/qa` keeps this offline.

## Offline CPU replay

After preparation, run the following commands. If you set a different output directory above, pass it with `--local-inputs DIR` to both driver commands. PyArrow is only needed for Parquet input preparation and source acquisition.

```sh
python3 -B reproduce.py --check paper --bundled --work ../../paper-run
python3 -B reproduce.py --run paper --bundled --work ../../paper-run
python3 -B compare.py ../../paper-run
```

Choose a **fresh work directory** outside `study/`. Here `../../paper-run` is a new sibling of the release. The first command checks the specified destination before execution. Existing directories for stages to be run cause preflight to stop.

- `--plan` prints the stage order, frozen inputs and destinations. This is the default mode.
- `--check` checks local prerequisites, including package discovery, compiler presence where required, selected file digests and the existence of referenced arrays. It runs no study code, compilation or downloads. It cannot establish compiler compatibility or validate every input value.
- `--run` repeats preflight and executes the named targets with their dependencies. Always name the target. With no target, planning and checking include the optional `gpu` path.

Each executed stage writes results under `WORK/STAGE/out/`. Look for `stage.log` beside `out/` for compiler and script output and `complete.json` for successful completion. Local-only `coderm` staging has no subprocess log. For instance, compare `../../paper-run/grouped/out/policy_summary.csv` with the corresponding reference table. The driver does not compare all outputs automatically. After an interruption, inspect the last log and use a new destination for the retry.

## What the bundled run reuses

`--bundled` freezes the following stages whenever the target needs them. The driver reads each frozen product directly, skips its prerequisites unless needed elsewhere and writes no new output or summary for that stage. **This also applies if you name the frozen stage itself.** Omit `--bundled` for the separate rebuilds below.

| Frozen stage | Input location | Work skipped |
|---|---|---|
| `validate` | `inputs/designs/frontiers.json` | Ordered-label identity suite and fitting the 117 designs |
| `weaver` | `inputs/weaver/` with `manifest.json` and seven panel arrays | Download and conversion of the original panels |
| `transfer` | `../../local-inputs/code/` with `code_manifest.csv` and 24 cell arrays | CodeRM acquisition, assembly and the original transfer and tie summaries |
| `words` | `inputs/words/word_cells.csv` and `inputs/words/witnesses/` | Search for pooled ordered-label alternatives |

The `fresh` stage **runs** using four reconstructed archives in `../../local-inputs/logits/`. It recomputes the categorical policy expectations for 16 configurations on ARC-Challenge and OpenBookQA. The driver verifies the archive digest or every uncompressed array against the saved ledger. New inference is a separate option.

## Which outputs to inspect

`archive` runs the analyses through `controls`, including their prerequisites. `paper` adds `identity`, `collision`, `fresh`, `grouped`, `matched`, `visits`, `finite`, `affine`, `mixed`, `disclosure`, `likelihood`, `prefix`, `mixeval`, `merged`, `cancel`, `skip`, `top`, `shrink` and `third`. Multiple targets in one invocation share prerequisites. For a smaller offline run without a compiler, use `python3 reproduce.py --run grouped --bundled --work ../grouped-run`. This also runs `hard`, `point`, `controls` and `fresh`. A separate `python3 -B compare.py ../../paper-run` checks all twenty-seven replayed stages against the bundled files.

| Stage | Recomputed analysis | Selected files under `out/` |
|---|---|---|
| `replay` | One-label decisions on archived panels, including duplicate-row sensitivity | `summary.csv`, `decisions.csv`, `dedup.csv` |
| `depth` | Alternative collection depths and raw candidate-index simulation checks on the archives | `fresh_summary.csv`, `raw.csv` |
| `paired` | Nested and signed pairs under expected label budgets | `pairs_summary.csv` |
| `hard` | Pair estimators under hard caps, with direct simulation checks | `capped_summary.csv`, `capped_checks.csv` |
| `blocks` | Independent block moments, sensitivity checks and certified brackets for the supplied designs | `block_summary.csv`, `thresholds.csv` |
| `sharp` | Depth sweep, mirror examples and exploratory depth-24 versus depth-32 pilot | `sharp.csv`, `mirror.csv`, `pilot.csv` |
| `point` | Pointwise identification from short curves and constrained voting rules | `pointwise_summary.csv`, `ballot_summary.csv` |
| `controls` | Conditional and hybrid estimators, decision costs and vote certificates | `enhanced_summary.csv`, `vote_brackets.csv` |
| `identity` | Integer recheck of pooled word witnesses and alternatives when the question ID is observed | `witness_check.csv`, `observed_summary.csv` |
| `collision` | Recheck of the pooled example and a separate search using scores and IDs with fixed or unknown monotone calibration | `witness_proof.json`, `collision_summary.csv` |
| `fresh` | Legal-option curves, estimator risks and the known-score-distribution comparison | `prospective_curves.csv`, `prospective_summary.csv` |
| `grouped` | One slate per balanced group sampled in proportion to its retention probability, the score-only depth-16 versus depth-24 pilot and stress tests | `policies.csv`, `policy_summary.csv`, `stress.csv` |
| `matched` | Paired information controls, estimation with and without the score distribution, pilot baselines and direct conditional enumeration | `matched.csv`, `estimation.csv`, `pilot_comparison.csv`, `conditional_validation.csv` |
| `visits` | Repeated visits to distinguish the same 75 proposed deterministic pairs using identifiable candidates under unknown score scales | `order_all_visits.csv`, `order_summary.csv` |
| `finite` | Decision margins for the 4,800-candidate budget, including certificates excluding the remaining integer depths | `common_depth.csv`, `common_certificates.json` |
| `affine` | Common-depth minimax affine RMSE intervals and evaluation on the 16 categorical systems | `affine.csv`, `affine_certificates.json`, `affine_fresh.csv` |
| `mixed` | Search for a fixed schedule and upper and lower affine risk certificates across depths | `mixed.csv`, `mixed_certificates.json` |
| `disclosure` | Compare observation of ties, score levels and candidate identities on the same deterministic pairs | `disclosure.csv`, `disclosure_summary.csv` |
| `likelihood` | Exact bounds for both errors of a clipped, rounded likelihood test on GPQA | `likelihood.json` |
| `prefix` | Sensitivity to the pair cap, deployment budgets, common complete tasks and reweighting by question | `prefix_sensitivity_summary.csv`, `prefix_sensitivity_draws.csv`, `prefix_sensitivity_cells.csv` |
| `mixeval` | Estimation and decisions at fixed rank information across 135 systems | `mixed_transfer.csv`, `mixed_transfer_summary.csv` |
| `merged` | Repeat the estimation comparison with equal-score blocks visible | `merged.csv`, `merged_summary.csv` |
| `cancel` | Impose zero coefficient sum at each depth and check the balanced design | `balanced.json`, `balanced.csv`, `balanced_summary.csv` |
| `skip` | Drop only fully tied short slates with compensation and compute seven stronger common-depth witnesses | `skip_certificate.json`, `skip.csv`, `skip_summary.csv` |
| `top` | Drop all transferred mass at a short winner and compensate per deep block | `top_certificate.json`, `top.csv`, `top_summary.csv` |
| `shrink` | Compare scaling rules, including fits excluding the target domain, and forced-decision regret | `shrinkage.csv`, `shrinkage_cells.csv`, `regret.csv` |
| `third` | Check the 246-vote design against earlier methods with the same populations, caps and two deployment charges | `third.csv`, `third_cells.csv`, `third_summary.csv` |

In `identity`, an exact match covers all 256 ranked binary label sequences of length eight. A finite-sample error bound can also hold for two different laws. The integer and rational certificate checks establish specific identities or bounds. The analyses also use floating-point integration, optimization and seeded simulation checks. Compare scientific quantities at the reported precision and check certificate decisions separately. Timing fields, solver proposals and floating-point output can vary. A failed search for an alternative does not establish identification.

## Optional rebuilds

### Exact identities and design fits

```sh
python3 reproduce.py --run validate --work ../design-run
```

This data-free stage checks all binary words at depths 1 through 12, checks binomial cutoffs and fits the design grid. Inspect `validate/out/words.json` and `validate/out/frontiers.json`. Downstream stages require pinned byte digests for the design file and panel manifests. Solver or serialization differences can yield a valid rebuild with a different digest. Keep that result separately and use the bundled files for replay. Preserve line endings and the original JSON and CSV formatting.

### Repeat the pooled search

```sh
python3 reproduce.py --run words --work ../search-run \
  --frozen validate=inputs/designs --frozen weaver=inputs/weaver \
  --frozen transfer=../../local-inputs/code
```

This compiles `word_law.cpp` and runs time-limited optimization. Use `words/out/word_cells.csv` and `words/out/witnesses/` to inspect the proposals. For the published example, use the bundled proposals with `identity` or `collision`. Both require an exact witness for the first configuration, which an independent search may miss.

### Reconstruct from original sources

Keep original downloads and any staged copies outside the release. Obtain them under the applicable source terms and do not redistribute the raw files. Downloads through the stage driver require both `--run` and `--allow-download`. The driver never downloads model weights or the CodeRM archive.

- To rebuild Weaver panels, install PyArrow and run `python3 reproduce.py --run weaver --allow-download --work ../weaver-run`. This uses the revisions in `study/sources.json` and requires server support for HTTP byte ranges.
- For CodeRM, obtain the original compressed archive identified by `study/code_sources.json`. The driver always requires this archive locally and verifies its SHA-256. The following offline example uses existing compact label JSON files, one per label key in that manifest, and the bundled Weaver panels and designs. Each JSON object stores the pinned path, Git blob SHA and a labels list of task identifiers paired with 100 pass bits. The extraction code is in [code_data.py](study/code_data.py).

```sh
python3 reproduce.py --run transfer --work ../transfer-run \
  --frozen validate=inputs/designs --frozen weaver=inputs/weaver \
  --coderm ../../sources/output.tar.gz --labels ../../sources/coderm-labels
```

To build the compact labels from the pinned annotations, replace `--labels ../../sources/coderm-labels` with `--allow-download`. Keep the archive in place because staging can create a symlink to it. The transfer stage reads recorded test outcomes without executing submitted code. It writes `code_summary.csv` and `tie_summary.csv` alongside the reconstructed panels.

### Capture new logits on a GPU

Use a separate CUDA environment with bfloat16 support and the dependencies in `study/requirements-gpu.txt`. Follow `study/prospective_sources.json` for checkpoint and QA file names. Place each file under `MODEL_ROOT/<model key>/<file>` or `QA_ROOT/<dataset key>/<file>`, preserving subdirectories. For locally prepared inputs, check the files before starting inference.

```sh
python3 reproduce.py --check gpu --work ../capture-run \
  --model-root ../models --qa-root ../qa
python3 reproduce.py --run gpu --work ../capture-run \
  --model-root ../models --qa-root ../qa
```

The flags default to `MODEL_ROOT` and `QA_ROOT`. With `QA_ROOT` unset, replace `--qa-root ../qa` with `--allow-download` to fetch the two QA splits. Model weights must always be local. Preflight checks checkpoint sizes and local QA digests. Capture verifies model digests, runs inference and analyzes its own arrays. Hardware and library differences can change logits. The `fresh` path accepts only the four pinned archives.

## Reusing completed stages

Pass `--frozen STAGE=DIR` once per product, pointing directly to its `out/` directory or equivalent. Explicit paths take precedence over bundled defaults. Supply only stages still needed after skipping dependencies. In addition to the four frozen stages, the driver accepts `hard` (`capped_cells.csv`), `point` (`vote_certificates.json`), `controls` (`enhanced_cells.csv`) and `fresh` (the two prospective curve and estimator tables plus the four logit arrays for `matched`). Use complete tables with their original row order.

This example reruns only the grouped comparisons from a completed CPU run.

```sh
python3 reproduce.py --run grouped --work ../policy-run \
  --frozen controls=../../paper-run/controls/out \
  --frozen fresh=../../paper-run/fresh/out
```

## Scope

The archive analyses target the stored finite populations. Primary sampling retains repeated rows with their empirical weights and draws candidate positions with replacement, resolving score ties with independent random priorities. Missing CodeRM test executions count as nonpasses in the primary scores. The saved logits describe choices among legal answer letters. These results do not measure free-text generation, wall-clock savings or performance on unseen populations. See the protocols in `study/` for the sensitivity sets and exploratory comparisons.
