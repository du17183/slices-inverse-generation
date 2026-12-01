# P79 performance and resource tradeoffs

The five panels show the test ALIGNN joint yield against the offered labelled fine-tuning budget, the selected checkpoint's cumulative CUDA-event time, its trainable parameter count, strict-library-out yield, and within-process peak reserved GPU memory. Markers encode training objective and budget. The dashed line traces the nondominated point estimates within each panel.

Each point comes from 500 requests paired by 25 generation batches. All methods share one training seed, one fixed D25 subset, the same C2 policy, and the formation-energy window −1.00 ±0.35 eV/atom. The temperature control uses T=1.08. Frozen inference carries zero fine-tuning time and parameters. Panel e displays the eight trained methods because the horizontal axis measures training memory. Legacy B1/B2 record peak memory across the original full arm. Resource comparisons also have a same-batch, same-card benchmark.

The Pareto envelope is descriptive. Confidence intervals for the selected comparisons were computed by rerunning set deduplication within each of 4,000 paired request-batch bootstrap draws. These intervals appear in the generation report.

[Source data](../reports/P79_experiment_summary.csv) · [Paired statistics](../test/analysis/pairwise_bootstrap.json) · [Plotting code](../src/plot79.py)
