"""Recompute all historical matrices and classify physical information availability."""
from collections import Counter
from pathlib import Path
import time

import numpy as np
from common75 import *
from component_reconstructor import ComponentAwareReconstructor


def main():
    host()
    start=time.monotonic()
    source=read(P74/"periodic_graph/disconnected_145.json")
    engine=ComponentAwareReconstructor()
    receipts=[]
    family_rows=[]
    graph_rows=[]
    nulls=[]
    outcomes=[]
    ar=[]

    for i,row in enumerate(source):
        text=row["original_slices"]
        sid=row["sample_id"]
        started=time.monotonic()
        out=engine.reconstruct(text,sample_id=sid,include_matrices=True)
        assert out["status"]=="PARAMETERIZED_RECONSTRUCTION" and out["cif"] is None, (sid,out.get("error"))
        g=out["graph"]
        assert g["periodic_lift_components"]==row["lift_components"]
        k=len(g["components"])
        n=len(g["elements"])
        m=len(g["matrix_edges"])
        d=m+k-1
        assert g["exact_scalar_rank"]==n-k
        assert g["exact_arc_rank"]==m and g["spectra"]["arc_matrix"]["rank"]==m
        assert g["spectra"]["one_anchor"]["nullity"]==k-1
        assert 3*(k-1)==g["relative_translation_dof_without_external_geometry"]
        assert len(g["original_rhs"])==d and len(g["compatible_rhs"])==m
        orig_cols={}
        compared={"incidence":"incidence","cycle":"cycle","cocycle":"cocycle","arc_matrix":"arc_matrix",
                  "original_rhs":"original_rhs","compatible_rhs":"proof_rhs","matrix_edges":"edges",
                  "raw_edges":"raw_edges","component_indicator_nullspace":"component_indicator_basis"}
        with np.load(P74/row["matrices"],allow_pickle=False) as archive:
            for a,b in compared.items():
                assert np.array_equal(g[a],archive[b]), (sid,a)
                orig_cols[a]=np.asarray(g[a])
            assert np.allclose(g["harmonic_component_coordinates"],archive["within_component_fractional_gauge"],rtol=0,atol=2e-13)
        if row["historical_group"]=="MATRIX_EXCEPTION":
            assert row["history_shape"]==[m,m,d,3]
        # Closed matrix/rhs proof, independent of inverse output or historical structure.
        assert np.allclose(np.array(g["arc_matrix"])@np.array(g["harmonic_arcs"]),g["compatible_rhs"],atol=1e-11)
        tag=row["request_id"]
        dest="matrices/"+tag+".npz"
        np.savez_compressed(H/dest,**orig_cols)
        family=out["family"]
        # Capital C denotes a physically unobserved cell; D records unfixed internal geometry.
        classes=["C"]
        if any(not x for x in family["component_internal_identifiable"]):
            classes+=["D"]
        assert len(classes)==2  # all graphs in this historical cohort have some nontrivial component
        if row["historical_group"]=="UPSTREAM_OTHER":
            classes+=["F_LEGACY_OBSERVED"]
        assert not family["cell_identifiable"] and not any(family["component_relative_identifiable"])
        graph_rows.append(dict(sample_id=sid,source=row["original_generation"],original_slices=text,
             original_token_ids=row["raw_token_ids"],old_outcome=row["original_outcome"],
             matrices=dest,**{key:g[key] for key in g if key not in compared},raw_edges=g["raw_edges"],
             matrix_edges=g["matrix_edges"]))
        nulls.append(dict(sample_id=sid,component_basis=g["component_indicator_nullspace"],
                          spectra=g["spectra"],anchor0_scalar_deficit=k-1,
                          relative_dofs=3*(k-1),original_arc_left=[m,m],original_rhs=[d,3],compatible_rhs=[m,3]))
        family_rows.append(dict(sample_id=sid,status=out["status"],family_id=out["family_id"],classification=classes,
             lattice_identifiable=False,geometric_constraints_present=False,relative_translation_dofs=3*(k-1),
             total_cartesian_dofs=family["cartesian_free_dim"],
             independent_intra_component_dofs=3*(n-k),unfixed_cell_linear_parameters=9,
             lattice_open_domain="positive oriented nonsingular cell; solving no physical priors",
             harmonic_coordinates_not_observed=True,family=family))
        ar.append(dict(sample_id=sid,groups=k,components=g["components"],voltage_subgroups=g["voltage_subgroups"],
             coordinate_model="component gauge, unitless fractional coordinates", internal_models=g["internal_models"],
             harmonic_coordinates=g["harmonic_component_coordinates"],arc_residual=max(g["harmonic_residuals"])))
        elapsed=time.monotonic()-started
        receipts.append(audit_receipt(sid,row["raw_token_ids"],row["historical_group"],out,elapsed))
        outcomes.append(dict(id=sid,group=row["historical_group"],n=n,m=m,k=k,lift=row["lift_components"],
             legacy_rhs_rows=d,rank=g["exact_scalar_rank"],deficit=k-1,relative_dofs=3*(k-1),
             rank_lattice_integer=g["joint_voltage_rank"],type="|".join(classes),status=out["status"],
             cell_identifiable=family["cell_identifiable"],full_unique=False))
        if i==0 or (i+1)%40==0:print("matrix+interface",i+1,elapsed,flush=True)

    write("graph_components/145_graphs.json",graph_rows)
    write("nullspace/145_spectra.json",nulls)
    write("component_geometry/145_internal_components.json",ar)
    write("parameterized_structures/145_families.json",family_rows)
    csvout("parameterized_structures/145_summary.csv",outcomes)
    csvout("regression/history_145.csv",receipts)
    write("statistics/history.json",dict(n=len(source),class_counts=Counter(row["type"] for row in outcomes),
             group_counts=Counter(row["group"] for row in outcomes),
             pooled_rank=Counter(row["rank_lattice_integer"] for row in outcomes),
             lift=Counter(str(row["lift"]) for row in outcomes),status=Counter(r["status"] for r in outcomes),
             total_time_secs=time.monotonic()-start))
    print(read(H/"statistics/history.json"),flush=True)


if __name__=="__main__":main()
