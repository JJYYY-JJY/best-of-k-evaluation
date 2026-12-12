# Sources and scope

## Original code

The [MIT License](LICENSE) applies to Junye Ji’s original Python and C++ code in [scripts](scripts/) and [reproduction](reproduction/), including the evaluation library, checks, analysis and plotting code. The grant excludes the manuscripts and their LaTeX, rendered figures, numerical inputs, tables, certificates and third-party material. A license for the plotting code does not license the resulting figures.

## Numerical material

The main paper describes the populations in Appendix H. The repository contains compact numerical records and analysis outputs. It omits the original prompt and response text, generated programs, raw execution archive, and model weights. The table distinguishes distributed material from inputs that readers reconstruct on their own machines. Consult the upstream terms for each source before reusing or distributing its material.

| Collection | What the replay uses | Source record |
|---|---|---|
| Weaver | Included under the [upstream MIT notice](licenses/Weaver-MIT.txt). Ordered score levels, correctness indicators, score-field names and hashed question identifiers preserve ties. | [Seven dataset identifiers, revisions, hashes and license metadata](reproduction/study/sources.json) from [Hazy Research](https://huggingface.co/hazyresearch) |
| CodeRM | Only analysis outputs, hashes, counts and proposed counterfactual edits are supplied. Task identifiers, candidate labels, test scores and missing-check arrays are reconstructed locally from the execution archive and annotations. | [Repository revision, result archive and annotation hashes](reproduction/study/code_sources.json) from [CodeRM](https://github.com/RUCKBReasoning/CodeRM) |
| Categorical answer selection | Included model outputs are letter logits and verifier scores measured with Qwen3-1.7B and Qwen3-8B. Readers reconstruct option masks and correct answers locally on ARC-Challenge and OpenBookQA. | [Pinned checkpoints and test splits](reproduction/study/prospective_sources.json), [ARC](https://huggingface.co/datasets/allenai/ai2_arc), [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa), [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |

The [Weaver project](https://github.com/HazyResearch/scaling-verification) and its panel manifests identify the upstream authors and MIT terms. We converted scores to ordinal levels and retained the original multiplicities. The ARC dataset card lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The OpenBookQA dataset card lists its license as unknown. The CodeRM project links the [execution archive](https://drive.google.com/drive/folders/1-wUvy9Ox49V5CY38TMjCr5RlLysapyyj) separately. The [CodeRM paper](https://aclanthology.org/2025.acl-long.343/) discusses training data and models. We do not extend that statement to the execution archive. The code license here grants no rights to those source collections.

For original acquisition and transformations, see the [driver guide](reproduction/DRIVER.md), [Weaver loader](reproduction/study/fetch.py), [CodeRM loader](reproduction/study/code_data.py) and [categorical inference protocol](reproduction/study/prospective_protocol.md). The analyses concern the recorded populations. Source-specific limitations and the effects of ties are discussed in the papers.
