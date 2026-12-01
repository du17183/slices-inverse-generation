# SLICES-based Inverse Crystal Structure Generation with MatterGPT

[中文](README_CN.md) · [English](README_EN.md) · [CPU reproduction](docs/reproducibility.md) · [Experiment registry](docs/experiment_registry.md) · [Negative results](docs/negative_results.md)

This research archive explores computer-science algorithms for conditional inverse crystal generation. It uses a MatterGPT Transformer to generate SLICES strings, then reconstructs and evaluates fixed-composition candidates. The archived studies cover baselines, architecture and objective experiments, constraints, inference scheduling, and negative results through P115.

## Final system

**MLE + C2 + D4** uses fixed model weights. C2 controls legal tokens, node references, coverage and EOS under a finite token budget. It generates eight candidates. D4 filters candidates using the frozen quality rule, retains the highest-ranked eligible candidate, and then chooses candidates by MaxMin structural distance. It uses quality-order fallback when the eligible set cannot fill three output slots.

[P115 decision](artifacts/final_results/P115/reports/P115_GO_STOP_Decision.md) · [C2](docs/methods/c2.md) · [D4](docs/methods/d4.md) · [B2 scheduler](docs/inference/b2.md)

| P115 arm | Reasonable CIF rate | Unique valid structure rate | Mean same-composition fingerprint distance | Joint proxy hit |
| --- | ---: | ---: | ---: | ---: |
| C0 + D2 | 89.53% | 64.10% | 0.04627 | 69.87% |
| C0 + D4 | 89.53% | 71.69% | 0.08433 | 69.76% |
| C2 + D2 | 99.79% | 74.04% | 0.05197 | 77.88% |
| C2 + D4 | 99.79% | 82.16% | 0.09292 | 77.78% |

P115 compares 104 fixed-composition targets and three frozen checkpoints, with 936 output slots per arm. C2 raises reasonable CIF yield before selection from **76.20% to 92.79%**. D4 in the C2 pool increases mean fingerprint distance by **78.79%** and unique valid structure rate by **8.12 percentage points**, passing the four prespecified same-pool quality guards. Deduplication across training checkpoints gives **590 → 656** unique valid CIFs in the C2 pool. The adjusted analysis did not establish a positive interaction between the two components.

These results apply to the studied target panel and frozen checkpoints. Property matches are proxy evaluations. Generalization to new compositions, DFT physical quality and C2 end-to-end acceleration remain unverified.

## Reproduce from a clone

```bash
python -m pip install -r environment/replay-requirements.txt
python -B tests/test_cpu.py
python -B scripts/replay_p115.py
sha256sum -c --quiet manifests/SHA256SUMS
```

The replay uses released candidate scores and distance matrices with the frozen D2/D4 source. It checks the chosen outputs, main table, paired intervals and quality guards without model inference. The exact frozen MLE weights are in the [P115 checkpoint Release](https://github.com/du17183/slices-inverse-generation/releases/tag/p115-mle-weights-v1). See the [scope and asset restoration notes](docs/reproducibility.md).

## Research history and terms

[Timeline](docs/research_timeline.md) · [Decision index](docs/research_decisions.md) · [Negative results](docs/negative_results.md) · [Prompts](docs/prompts/INDEX.csv) · [Research limitations](docs/research_limitations.md)

The Git tree preserves historical source organization under `archive/`. Public copies can replace deployment identifiers with documented placeholders. Source headers and component licenses apply to third-party materials. The repository adds no blanket license for original code, prompts, data, or trained assets. See the [license audit](LICENSE_AUDIT.md) and [asset manifest](manifests/PUBLIC_ASSET_INVENTORY.csv) for file-specific provenance.
