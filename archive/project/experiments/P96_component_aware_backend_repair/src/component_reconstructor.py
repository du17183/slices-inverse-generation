"""Parameterize only what the observed graph and geometric measurements identify."""
from dataclasses import asdict
import numpy as np

from geometry_constraints import Constraints, solve_observations


def describe(raw, graph, constraints=None):
    constraints = constraints or Constraints()
    solved = solve_observations(raw, graph["components"], constraints)
    k=len(graph["components"])
    distinct_offsets=[]
    for nodes, offset_dim in zip(graph["components"][1:],solved["relative_rank_per_component"],strict=True):
        distinct_offsets.append(dict(root=nodes[0], component_nodes=nodes, unresolved_coordinates=offset_dim))
    return dict(
        equations="rows of X are common Cartesian node coordinates followed by the three cell row vectors; X=X0+N@Y",
        evaluation="For each preserved edge j=(u,v,t), the Cartesian vector is X[v]-X[u]+t@L",
        shared_cell="One common L for all components, det(L)>0. Unobserved components and lattice parameters are symbolic.",
        quotient="Whole-crystal translations are gauge. Component offsets are modulo the shared lattice, with consistent periodic representatives.",
        domains="R^3 per free scalar row of N; satisfy affine and any declared distance constraints, plus physical regularity.",
        relative_offsets=distinct_offsets, unconstrained_relative_dof=3*(k-1),
        global_origin=solved["global_origin"], known_cell_A=solved["cell_A"],
        particular_A=solved["particular_A"], linear_nullspace=solved["linear_nullspace"],
        cartesian_free_dof=solved["linear_dof"], relative_translation_dof=solved["relative_dof"],
        relative_translation_dof_semantics=solved["relative_dof_semantics"],
        harmonic_gauge_fractional=graph["coordinates"].tolist(), harmonic_gauge_is_observation=False,
        harmonic_edge_vectors=graph["arcs"].tolist(), constraints_input=asdict(constraints),
        geometrical_system=solved["diagnostics"], unresolved_distances=solved["unresolved_distances"],
        internal_shape_identified=solved["internal_shape_identified"], unique_observed=solved["unique"],
        elements=list(raw.elements), ordered_raw_edges=[list(e) for e in raw.edges])
