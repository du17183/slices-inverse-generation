# Fixed pilot allocation and numerical rules

After the stage audit, choose every generated 0.01 Å S0→S1 observed target
loss, then fill to 12 generated with deterministic hash order and round-robin
across S0→S1 transition class, crystal system, and motif complexity (at most 10
or more than 10 sites). Choose 8 archived CIF reconstructions by the same
round-robin with target losses given priority. No test structure is selected by
a new G/T endpoint. Separate calibration uses all 20 original CIF controls,
not their fitted outputs. No new generations are needed for the pilot.

For G0, restore the archived S0 and obtain the pinned GFN-FF target from the
same native graph. Replay only the fit with its native L-BFGS-B arguments and
compare S0/S1 to the archived versions in the same site order, each within
2e-6 on coordinates and lattice. Stop that sample on identity disagreement.
No stages after fitting are re-run. G1 uses the nearest positive-definite
target metric (including common centered primitive settings and both trigonal
settings) and native cocycle degrees. G2 needs a nontrivial compatible
explicit group in S0 (up to 0.20 Å), exact agreement with encoded SG, and a
species-compatible, bijective mapping of its operations. Optimize the
nullspace of those linear orbit constraints and the rotation-invariant metric.
G3 initializes with combined metric/site projection when an exact group is
admitted, otherwise project only the metric, and resumes the original
element-wise lattice/cocycle fit. Report projection scope by sample.
The native maxfun, maxiter, factr, pgtol, finite-difference step, line-search
budget, and other constants are retained across arms. Reduced coordinates
use a conservative inner box for the exact site orbit and a positive-definite
normalized Gram neighborhood. Report the difference in feasible sets.
Uniform guard observations use OAM-S energy and MaxF, and, when requested,
OAM-L single-point energy. A candidate receives no physical guard pass if
any applicable comparison is unmeasured. Besides invalid geometry, geometry
restoration should not add a verified decrease in 0.01 Å hit, loss of exact
periodic equivalence, an increase of >0.05 eV/atom in OAM-S energy, or an
increase of >max(0.5 eV/Å, 20%) in OAM-S MaxF, against each paired G0/T0.
These are exploratory engineering tolerances, not DFT significance.

D fixed tolerance grid .10/.15/.20/.25/.30 with EconNN cutoff 10 Å. Distance
scales computed as actual local MEFIR, with fixed endpoint union and
analytical weight thresholds. Archive calibration reports with original CIF
distances, acceptance weights and any cutoff/degenerate cases. T2 and T3
freeze soft widths at (r_.10 - r_.30)/4 (floor 0.03 Å), d-scale halfway
between r_.20 and r_.30 for target edges, halfway between r_.10 and r_.20 for
nonedges. Restrict nonedges to at least two and at most twice the number of
target edges nearest the boundary, within the [.10,.30] threshold shell
expanded by one width. Freeze candidate sets from S0, use canonical periodic
edges, mean squared losses for target and candidate nonedge sets, nonedge
relative weight 0.5. Multiply the combined dimensionless loss by 0.10 times
native S0 objective magnitude, with a floor 0.01 in native units. Run only
if the CIF controls verify the distance/weight formula and representation
controls. Efficiency use wall time + nfev. No secondary optimization or
threshold adjustment after observing results.
