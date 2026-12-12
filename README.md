# Can Short Rankings Predict Best-of-K?

**Sharp Limits and Evaluation Design**

Junye Ji · Department of Mathematics, University of Washington

[Main paper (PDF)](main.pdf) · [LaTeX](main.tex) · [Frozen submission source](arxiv/best-of-k-main-arxiv.tar.gz) · [Extended paper](extended/paper.pdf) · [Evaluation SDK](reproduction/SDK.md)

A verifier ranks eight answers to a question. Would it choose a better answer from 64? Two systems can agree on the probability of every ordered sequence of correctness labels at depth eight yet select a correct answer at depth 64 with probabilities **14.1% and 85.9%**.

The paper establishes a sharp limit on what short rankings reveal. It then asks how to spend a fixed budget of scores and labels to estimate a change in accuracy or decide its sign. The main paper has nine pages of text followed by references and proofs. The extended paper includes the proof for the tie adjustment in Proposition 10.

## Start here

| Goal | Entry point |
|---|---|
| Check the frozen source and Table 2 | [Release check](scripts/verify.py) |
| Reproduce the numerical certificates offline | [Reproduction guide](reproduction/README.md) |
| Choose which answers to label | [SDK examples](reproduction/SDK.md) and [mixed designs](reproduction/mixed_design.py) |
| Recompute the tables from locally prepared inputs | [CPU replay and optional source rebuilds](reproduction/DRIVER.md) |
| Trace the data and distinguish code from other materials | [Sources and scope](SOURCES.md) |

Run these commands from the repository root with Python 3.11 or newer. They require only the standard library and work offline.

```sh
python3 -B scripts/verify.py
python3 -B reproduction/quickcheck.py
```

The first command checks the SHA-256 of the frozen submission archive, compares each member with the checked-in source, checks the distribution manifests and reconstructs the 18 entries in Table 2. The second runs the SDK tests and the mathematical certificate checks, including the bounds used in Table 1.

## Interpreting the results

For the comparison from eight to sixteen candidates, the limits are **4,800 scores and 300 labels**. The two-depth rule uses 104 rankings of depth 15 and 135 of depth 24, spending 239 labels. Theorem 6 concerns the original votes under rank-only observation. Equation (14) uses visible ties and has its own estimation bound.

The practical comparisons are exploratory. The configurations share data, and the result depends on the action being evaluated, the use of ties and the amount of shrinkage. See Figure 4 and Table 2 for the zero-change baseline and the common-multiplier comparison.

| Result in the main paper | Materials to inspect |
|---|---|
| Theorem 1 and Figure 2 | [Ordered words](reproduction/study/ordered_exact.py) and [GPQA witness](reproduction/inputs/collision/witness.json) |
| Theorem 6 and Appendix E | [239 votes](reproduction/check_mixture.py), [direction bound](reproduction/check_direction.py) and [RMSE bound](reproduction/check_once.py) |
| Table 1 and Appendix G | [Eight-depth coefficients and dual witness](reproduction/tables/mixed/mixed_certificates.json), [price check](reproduction/check_price.py) and [adaptive bound](reproduction/check_unrestricted.py) |
| Equation (14) and Appendix H | [Extended proof](extended/paper.tex), [tie-adjustment check](reproduction/check_omission.py) and [numerical witness](reproduction/tables/top/top_certificate.json) |
| Table 2 | [Merged ranks](reproduction/tables/merged/merged.csv), [adjusted estimates](reproduction/tables/top/top.csv) and [shrinkage comparisons](reproduction/tables/shrink/shrinkage.csv) |

## Recompute the empirical results

The two offline checks above work from a clean clone. The full population replay also needs local CodeRM execution results, annotations and two public QA test splits. The repository includes the recorded model outputs without their answer keys. It contains no CodeRM candidate arrays.

See the [input preparation and replay instructions](reproduction/DRIVER.md) for pinned sources, a completely offline option and an optional download command. Once prepared, the CPU replay uses no GPU or model weights.

## Build the papers

The [submission archive](arxiv/best-of-k-main-arxiv.tar.gz) is fixed. It contains the main source and four figures. The [checksums](arxiv/SHA256SUMS) also identify the reviewed PDF. From the repository root, compile into a separate directory with TeX Live and latexmk.

```sh
export TZ=UTC SOURCE_DATE_EPOCH=1797096600
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/main main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/extended extended/paper.tex
```

Both manuscripts read figures from the root [figs](figs/) directory. The reference build used TeX Live 2025. Different TeX distributions can change PDF bytes. The extended PDF also carries a build-dependent trailer identifier. The verification script checks the frozen main files directly.

## Citation

```bibtex
@unpublished{ji2026short,
  author = {Ji, Junye},
  title  = {Can Short Rankings Predict {Best-of-K}? Sharp Limits and Evaluation Design},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/JJYYY-JJY/best-of-k-evaluation}
}
```

## License

The [MIT License](LICENSE) applies only to original source code by Junye Ji. The manuscripts, figures, tables, data, and third-party materials are excluded from this grant. See [Sources and scope](SOURCES.md) for attribution and provenance.
