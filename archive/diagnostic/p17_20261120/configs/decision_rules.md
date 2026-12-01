# P1.7 execution and decision rules

A uses checkpoints 43–45, ten paired batches of 50 per checkpoint, all five P1.6
property settings and cycling across seven crystal systems. Batch seeds are
1609710000 + 100*(train_seed-43) + group. Paired arms use identical starts and
415 tokens, temperature 0.9, top-k 50, top-p 0.9. Full-structure yield is the
primary endpoint on all assigned requests. To promote Reserve, require a
positive yield difference in all three checkpoints, hierarchical paired 95%
interval lower bound above zero, and no decrease in audited graph yield in
any checkpoint. Report each checkpoint and pooled intervals. Uniqueness and
novelty use the P1.6 comparator and the same training reference. Reuse decoder
receipts for exact text identities only, after verifying old receipt and
structure hashes. No new checkpoint training.

B uses all 44 protected P1.6 snapshots. Explicitly distinguish detector failure,
nonmatching crystal system and unknown telemetry. Four loss counterfactuals
swap all lattice vectors or all fractional coordinates at fixed ordering.
A metric-compatibility result in an arbitrary input basis is not a space-group
result. Use the archived original basis and standardized conventional settings
only when a respective detector assignment exists. Report setting limitations.

C pilot compares original fit with crystal metric fitting (G1), metric+sites
constrained by compatible explicit group operations (G2), and projection followed
by original fitting (G3). Use the same prefit snapshot, original objective and
budget where feasible. Count infeasible and ambiguous group/embedding mappings
as unavailable or failed; report all allocated samples. Include every known
.01-A loss plus contrasting cases and CIF controls. A lattice result alone
cannot establish symmetry, and a compatible input prefix is a hypothesis.
Retain a family only if intended improvements are paired and the number of
geometric guard failures or verified topology losses does not increase.

D freezes EconNN tol [.10,.15,.20,.25,.30] and cutoff 10 Å. At fixed geometry
changes identify algorithm sensitivity. Validate equivalence with positive
controls, including reindexing, reversed edges, per-site gauge and unimodular
representations. Compare across stages at fixed tol independently.
E evaluates T0/T1/T2/T3 on the same pilot rows, with calibrated local distance
scale and nearby nonedges only. Primary topology endpoint is fraction of
tolerances giving exact representation-invariant equivalence to the input.
A candidate must improve the mean by at least 0.10, exceed T0 at two or more
tolerances, and have no increase in severe geometrical guard failures. Report
raw paired differences for the full matrix and exploratory subgroup results.
Record invalid geometries, distances <0.50 Å, volume/atom <2 Å³, unavailable
energies and forces (when applicable), convergence and optimization budget.
No learning-network rollout is authorized by this analysis.
