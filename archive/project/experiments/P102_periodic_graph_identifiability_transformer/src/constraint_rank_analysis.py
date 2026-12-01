"""Audit frozen P96 matrices without running the reconstruction pipeline."""
from collections import Counter
import time

import numpy as np

from common102 import *
from periodic_graph_analysis import VoltageForest, graph_features,groups_for,rank3


def edge_marginals(n,edges):
    state=VoltageForest(n)
    base=[]
    result=[]
    old_axis=set()
    for slot,(u,v,a,b,c) in enumerate(edges):
        t=(a,b,c)
        before=rank3(w for arr in state.cycles for w in arr)
        mode=state.add(u,v,t)
        after=rank3(w for arr in state.cycles for w in arr)
        axes={i for i,v in enumerate(t) if v}
        result.append(dict(slot=slot,u=u,v=v,voltage=t,step=mode,delta_incidence_rank=int(mode=="merge"),
                           delta_cycle_voltage_rank=after-before,delta_axis_support=len(axes-old_axis),
                           parallel=u!=v and (u,v) in base,self_loop=u==v))
        old_axis.update(axes)
        base.append((u,v))
    return result


def main():
    start=time.monotonic()
    roster=rows(auth(96,"manifests/P96_disconnected_199_manifest.csv"))
    hist={r["sample_id"]:r for r in rows(auth(96,"reports/P96_component_family_results.csv")) if r["edition"]=="P93"}
    regression=rows(auth(96,"reports/P96_matrix_regression_results.csv"))
    cases={r["sample_id"]:r for r in regression}
    assert len(roster)==len(hist)==199 and len(cases)==194
    manifest=[]
    family=[]
    ranks=[]
    nulls=[]
    witnesses=[]
    for raw in roster:
        ident=raw["sample_id"]
        rr=Path(hist[ident]["path"])
        assert auth(96,str(rr.relative_to(P[96])))==rr
        f=read(rr)
        archive=Path(f["diagnostics"]["matrix_archive"])
        assert sha(archive)==f["diagnostics"]["matrix_sha256"]
        assert auth(96,str(archive.relative_to(P[96])))==archive
        # The raw input is an independently sealed manifest record.
        assert digest(raw["raw_slices"])==raw["input_sha256"]==f["input_sha256"]
        z=f["family"]
        with np.load(archive,allow_pickle=False) as a:
            Dd,C,F,A,b,x,y,edges=[a[q] for q in ("incidence","cycle","cocycle","matrix","rhs","coordinates","arcs","normalized_edges")]
        n=len(z["elements"])
        k=len(f["components"])
        m=len(edges)
        assert not np.any(C@Dd)
        assert np.array_equal(A,np.vstack([C,F]))
        assert np.array_equal(b,np.vstack([C@edges[:,2:],np.zeros((len(F),3),dtype=int)]))
        s=np.linalg.svd(A,compute_uv=False)
        rank=int(np.linalg.matrix_rank(A))
        rank_D=int(np.linalg.matrix_rank(Dd))
        cond=float(s[0]/s[-1])
        residual=float(np.max(np.abs(A@y-b)))
        err=float(np.max(np.abs(Dd@x+edges[:,2:]-y)))
        basis=np.zeros((n,k),dtype=int)
        for i,c in enumerate(f["components"]):basis[c,i]=1
        assert np.all(Dd@basis==0)
        assert rank==m and rank_D==n-k and residual<=f["diagnostics"]["residual_limit"] and err<=f["diagnostics"]["residual_limit"]
        num_res=float(z["geometrical_system"]["residual_A"])
        r_obs=z["geometrical_system"]["rank"]
        N=np.asarray(z["linear_nullspace"])
        root=z["global_origin"]
        assert N.shape==(n+3,n+3-r_obs) and np.allclose(N[root],0,atol=1e-12,rtol=0)
        new=graph_features(z["elements"],list(map(tuple,edges.tolist())))
        for observed,calculated in zip(f["voltage_subgroups"],new["subgroups"],strict=True):
            assert observed["nodes"]==calculated["nodes"] and observed["smith_invariants"]==calculated["smith"]
        cfg=z["constraints_input"]
        assert not any(cfg[key] for key in ("cell","edge_vectors","anchors","offsets","distances"))
        assert z["relative_translation_dof"]==3*(k-1) and not z["unique_observed"] and not z["harmonic_gauge_is_observation"]
        e_summary=edge_marginals(n,edges.tolist())
        assert sum(a["delta_incidence_rank"] for a in e_summary)==rank_D
        assert sum(a["delta_cycle_voltage_rank"] for a in e_summary)==new["global_cycle_voltage_rank"]
        witnesses.append(dict(sample_id=ident,order="P96 normalized order, marginal accounting",edges=e_summary))
        status="UNDERDETERMINED"
        row=dict(sample_id=ident,graph_sha256=f["graph_cert_sha256"],input_sha256=f["input_sha256"],
            composition=new["composition_group"],n=n,m=m,raw_m=f["raw_edge_count"],k=k,axes=raw["axis_count"],lift=f["periodic_lift"],
            voltage_subgroups=f["voltage_subgroups"],incidence_scalar_rank=rank_D,incidence_scalar_nullity=n-rank_D,
            incidence_cartesian_rank=3*rank_D,raw_node_vector_nullity=3*(n-rank_D),relative_dof=z["relative_translation_dof"],
            arc_scalar_rank=rank,arc_scalar_nullity=m-rank,arc_scalar_equation_count=m,arc_cartesian_rank=3*rank,
            arc_cartesian_unknown_count=3*m,arc_condition=cond,ill_conditioned_arc=cond>=1e8,
            observation_equation_scalar_rank=r_obs,observation_scalar_unknowns=n+3,
            observation_cartesian_rank=3*r_obs,observation_cartesian_unknowns=3*(n+3),
            observation_cartesian_equations=3*z["geometrical_system"]["linear_matrix_shape"][0],
            observation_residual_A=num_res,observation_cartesian_free_dof=z["cartesian_free_dof"],
            observed_cell=z["known_cell_A"],cell_identified=z["known_cell_A"] is not None,
            cross_component_observations=0,physical_internal_shapes_identified_geometrically=sum(z["internal_shape_identified"][j] and len(c)>1
                                      for j,c in enumerate(f["components"])),
            components=f["components"],harmonic_representative_is_observation=False,global_origin=root,
            system_residual=residual,edge_residual=err,identifiability=status,reason="independent relative offsets and missing Cartesian geometry",
            strongest_backend_label=f["status"],old_matrix_exception=ident in cases,
            true_self_loop_marginals=sum(o["self_loop"] and o["delta_cycle_voltage_rank"] for o in e_summary),
            parallel_edge_voltage_contributors=sum(o["parallel"] and o["delta_cycle_voltage_rank"] for o in e_summary))
        family.append(row)
        ranks.append({k:v for k,v in row.items() if "rank" in k or "marginals" in k or "equations" in k or "condition" in k or k in {"sample_id","n","m","k"}})
        nulls.append({k:v for k,v in row.items() if "nullity" in k or "dof" in k or "unknowns" in k or k in {"sample_id","n","m","k","global_origin"}})
        manifest.append(dict(sample_id=ident,input_sha256=f["input_sha256"],receipt=str(rr),receipt_sha256=sha(rr),
                             matrix_path=str(archive),matrix_sha256=sha(archive),saved_family_exists=True))
    write(D/"P102_edge_rank_marginals.json",witnesses)
    for fn,records in (("P102_disconnected_graph_identifiability.csv",family),("P102_constraint_rank_results.csv",ranks),
                       ("P102_nullspace_results.csv",nulls)):
        csvout(R/fn,records)
    csvout(M/"P102_199_graph_manifest.csv",manifest)
    regression48=rows(auth(96,"reports/P96_48_case_regression.csv"))
    original48={r["sample_id"]:r for r in rows(auth(96,"manifests/P96_48_regression_manifest.csv"))}
    e48=[]
    for r in regression48:
        if int(r["repeat"])!=1:continue
        q=original48[r["id"]]
        assert digest(q["raw_slices"])==r["input_sha256"]==q["input_sha256"]
        ds=json.loads(r["diagnostics"])
        e48.append(dict(id=r["id"],status=r["status"],CIF_sha_unchanged=truth(r["same_raw_cif"]),n=q["nodes"],
                        k=q["quotient_components"],independent_geometry_observation=False,
                        observed_affine_residual=None,incidence_rank=ds.get("incidence_rank"),arc_rank=ds.get("exact_rank"),
                        historical_cif=r["original_cif"],archived_cif=r["cif"],receipt=r["receipt"]))
    assert len(e48)==48
    csvout(R/"P102_regression48_readonly.csv",e48)
    summary=dict(n=len(family),ncomp=Counter(r["k"] for r in family),lift=Counter(str(r["lift"]) for r in family),
        observed_relative_dof=Counter(r["relative_dof"] for r in family),physical_cartesian_dof=Counter(r["observation_cartesian_free_dof"] for r in family),
        averages={x:float(np.mean([r[x] for r in family])) for x in ("n","m","arc_scalar_rank","arc_scalar_nullity","incidence_scalar_nullity",
                  "relative_dof","observation_cartesian_rank","observation_cartesian_free_dof")},
        max_cond=max(r["arc_condition"] for r in family),min_cond=min(r["arc_condition"] for r in family),
        max_residual=max(r["system_residual"] for r in family),n_ill_conditioned=sum(r["ill_conditioned_arc"] for r in family),
        sum_loop_voltage=sum(r["true_self_loop_marginals"] for r in family),sum_parallel_voltage=sum(r["parallel_edge_voltage_contributors"] for r in family),
        fixed48_status=Counter(r["status"] for r in e48),fixed48_sha_matches=sum(r["CIF_sha_unchanged"] is True for r in e48),
        wall_s=time.monotonic()-start)
    write(D/"P102_matrix_audit_summary.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    main()
