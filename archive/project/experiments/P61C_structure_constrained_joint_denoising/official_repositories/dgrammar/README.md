# Dgrammar

**Dgrammar: Efficient Constrained Decoding for DLMs**

[Paper](paper/main.pdf) · [LaTeX source](paper/source.zip) · [Experiment data](results/data.tar.gz)

Dgrammar combines frontier repair, adaptive batch unmasking, asynchronous grammar masks, and grammar-guided completion for LLaDA-8B-Instruct and Dream-7B.

On JSONSchemaBench medium test (511 matched instances, LLaDA, B200, seed 0):

| Method | schema@1 | Mean | p95 | Timeouts |
|---|---:|---:|---:|---:|
| Vanilla | 51.3% | 3.91 s | 5.65 s | 0 |
| LAVE | 76.1% | 30.56 s | 120.00 s | 65 |
| Dgrammar | **84.7%** | **5.24 s** | **12.70 s** | **0** |

## Reproduce scores

Run from the repository root. The archive contains 47 runs and the JSB and JSON-Bench reference data, with their original paths.

```bash
tar -xzf results/data.tar.gz
uv run --no-project --python 3.12 --with numpy --with jsonschema bench/analysis/tables.py
```

This CPU-only command prints Tables 1-4, the JSON-Bench rows of Table 5, Table 6, figure statistics, and seed results. Run mappings are in `bench/analysis/tables.py`. Scoring uses JSON parsing and default `jsonschema.validate`, without a format checker. JSON-Bench functional scoring preserves object-key order during re-serialization.

### SMILES

Install and authenticate Modal once:

```bash
uv tool install modal
modal setup
```

Create `dgrammar-results` in your Modal account if it does not exist. After extracting the data, upload the SMILES outputs and run the CPU scorer:

```bash
modal volume create dgrammar-results
for file in results/*/*/smiles*.jsonl; do
    modal volume put dgrammar-results "$file" "/${file#results/}"
done
modal run bench/score_smiles.py
```

The scorer defaults to the paper's four runs (167 instances each). Expected syn@1 / fun@1: Dgrammar LLaDA **100.0 / 3.0**, Dgrammar Dream **99.4 / 2.4**, Vanilla LLaDA **65.3 / 2.4**, Vanilla Dream **80.8 / 3.6**. CFG checks have a 10-second limit; one Vanilla Dream output times out. Functional scoring uses RDKit canonical equivalence. LAVE SMILES scores come from the cited paper.

## Run generation

The launchers install their dependencies in Modal images and use B200 GPUs. From the repository root:

```bash
cd bench
modal run modal_dgrammar_ablate.py --total 586 --chunks 8 \
    --dataset jsb_medium_test --max-resamples 500 --ac-mode ar
modal run modal_bench.py --method lave --total 586 --chunks 8 \
    --dataset jsb_medium_test --instance-timeout 120
```

Use `--method vanilla` or `--method igcd` for the other baselines. Add `--model-name Dream-org/Dream-v0-Instruct-7B` for Dream; use a Dgrammar resample cap of 2000 on JSB and SMILES.

| Benchmark | Dataset flag | Total | Dgrammar cap, LLaDA / Dream |
|---|---|---:|---:|
| JSB easy | `jsb_easy_test` | 577 | 500 / 2000 |
| JSB medium | `jsb_medium_test` | 586 | 500 / 2000 |
| JSB hard | `jsb_hard_test` | 368 | 500 / 2000 |
| JSON-Bench | `jsonschema` | 272 | 500 / 500 |
| SMILES | `smiles` | 167 | 500 / 2000 |

Each launch writes a timestamped run to `dgrammar-results`. Download it with `modal volume get dgrammar-results <remote-run> <local-directory>`. Update the scorer's run mappings to evaluate new outputs.

The baseline launcher fetches [ETH/IG-CD](https://github.com/eth-sri/constrained-diffusion) at `268235989f7bfb342b31db27f56d3c1466cb6adc` and [LAVE](https://github.com/zhangyitonggg/CD4dLLM) at `cb1736fa74fcb6a6e0b54e4fea5fba7128cfb49e`. It applies `bench/lave.patch` to remove a stale import. The Dgrammar-only launcher and SMILES scorer retain their upstream image builds. Each dependency retains its own license.

## Build the paper

Install a TeX distribution with `latexmk`. From the repository root:

```bash
unzip paper/source.zip
cd paper/latex
latexmk -pdf -interaction=nonstopmode -halt-on-error acl_latex.tex
```

The source bundle contains the manuscript, bibliography, two figures, and [ACL style files](https://github.com/acl-org/acl-style-files). The final PDF is `paper/main.pdf`.

## Code

- `dgrammar/`: decoder and grammar checkers.
- `bench/runner/`: four method runners.
- `bench/modal_dgrammar_ablate.py`: Dgrammar generation and ablations.
- `bench/modal_bench.py`: baseline generation.
- `bench/analysis/tables.py`: JSON and timing metrics.
- `bench/score_smiles.py`: CFG and RDKit metrics.
