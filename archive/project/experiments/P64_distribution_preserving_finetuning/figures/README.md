# Source data and scientific figure contract

The checkpoint grid asks when novelty, target hit and geometric diversity change along training. It uses the same 100 diagnostic requests at Seed 101. Missing C0 milestones are omitted from the corresponding trajectories and remain explicitly blank in the source tables.

The trade-off grid asks whether interpolation improves novelty while preserving generation quality. Comparisons use the complete fixed-development design, with curves showing the five alpha values for original-order MLE and K2. Scatter panels retain all development arms. The final panel displays independent C2 paired effects and centered request-group 95% intervals. Those intervals condition on the three weights selected for study.

Both are quantitative grids rendered in Python, with editable PDF and SVG text. Source data are the frozen trajectory, development means, parameter drift and formal comparison JSON. Point and line panels are descriptive. No measured observations were interpolated or removed for visual clarity.

- [Checkpoint data](../metrics/trajectory.json)
- [Development means](../metrics/development_means.json)
- [Parameter norms](../metrics/parameter_drift.json)
- [Confirmatory comparisons](../metrics/formal_comparisons.json)
- [Plotting source](../src/figure64.py)

The checkpoint grid uses C2 in panels a–c and C0 in d–f. Panels show the observed checkpoints joined to guide reading, with Seed 101 and 100 requests per measured checkpoint.

In the trade-off grid, panels a–c use the three source-mean development responses at 100 C2 requests per seed and arm. Panel d uses the complete alpha grid. Panel e uses the same Seed 101 checkpoint cohort as the trajectory, with purple for multi-view MLE, grey-brown for Hard-Min, deep blue for EML, rust for MLE and teal for K2. Panel f uses 500 independent C2 requests per arm and source. Points are source-mean paired differences, and bars are centered 95% request-group bootstrap intervals. Proxy hit uses −1.00±0.35 eV/atom. Novel yield uses the audited set of 1,903 training references.

Both rendered PDFs passed panel alignment, the 5 pt glyph floor and collision screening. Final-size panels were inspected. The 244–249 mm figures are landscape analysis exhibits with editable originals.
