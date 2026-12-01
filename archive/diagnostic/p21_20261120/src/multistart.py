"""Three certified geometry controls, with symmetry-restricted uniform refinement."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import time
import traceback

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from scipy.optimize import minimize
from symmetry_contract import site_displacements
from slices.core import SLICES
from slices.relax_backends import get_calculator

from constructive_identifiability import ds_record, label_pattern
from geometry_groups import matchers
from objective import Energy
from p20_common import actual_encoder,stable_number
from p21_common import OUT,P20,direct_graph,gkeys,jdump,read,save,store
from periodic_relation import relation
from recover import endpoints


def gate():
    from p21_common import rows
    all_points=read(OUT/"pilot_results.json")+read(OUT/"expansion_results.json")
    baseline={q["candidate_id"]:q for q in all_points if q["arm"]=="R0" and q["status"]=="OK"}
    witnesses=[]
    for q in all_points:
        cid=q["candidate_id"]
        if q["arm"] not in ("R2","R3") or q["status"]!="OK" or cid not in baseline:
            continue
        if baseline[cid]["relation"].startswith("DIFFERENT") and q["relation"]=="EQUIVALENT" and            q["edge_satisfied"]>=.95 and q["collision_count"]<=baseline[cid]["collision_count"] and q["collision_count"]==0:
            witnesses.append((cid,q["arm"],q["edge_satisfied"]))
    save(OUT/"D_gate.json",dict(allowed=bool(witnesses),witnesses=witnesses))
    return bool(witnesses)


def free_subspace(s):
    ds,std,_=ds_record(s)
    ker=site_displacements(s,ds)
    assert ker.shape[1]
    return ker,ds.hall_number,label_pattern(std)


def native_terms(s,text,g):
    d=SLICES(relax_model="none")
    d.from_SLICES(text)
    es=[(int(i),int(j),tuple(map(int,n))) for (i,j),n in zip(d.edge_indices,d.to_jimages,strict=True)]
    from periodic_graph_validator import edge_key
    assert {edge_key(*e) for e in es}==gkeys(g)
    target,pairs,weights=d.get_inner_p_target()
    net,_=d.convert_graph()
    import networkx as nx
    gr=nx.MultiGraph()
    gr.add_nodes_from(str(k+1) for k in range(len(s)))
    gr.add_edges_from(net)
    uncovered=d.get_uncovered_pair(gr)
    return es,dict(target=target,pairs=pairs,weights=weights,uncovered=uncovered,
                   uncovered_parameters=d.get_uncovered_pair_lj(uncovered),covered_parameters=d.get_covered_pair_lj(),
                   repulsion_lattice=s.lattice.matrix,angle_weight=.5,covered_depth=0.,
                   uncovered_depth=.01,repulsion=True)


def near_solve(s,g,edges,terms,ker,initial):
    x0=s.frac_coords
    owner=Energy(s.species,edges,terms,[(0.,100.,"NA",0,0,1.)]*len(edges),.55)
    L=s.lattice.matrix
    n=len(initial)
    def x(z):
        return x0+(ker@z).reshape(-1,3)
    def gf(z):
        cost,grad,*_=owner.compute(x(z),L,0.,None)
        return cost,EMAIL_REDACTED()
    native=minimize(gf,initial,method="L-BFGS-B",jac=True,
                    bounds=[(float(t)-.45,float(t)+.45) for t in initial],
                    options=dict(maxiter=100,maxfun=200,gtol=1e-6,ftol=1e-10))
    gauge=Structure(L,s.species,x(native.x))
    initial_geometry=endpoints(gauge,g)[0]
    if initial_geometry["min_distance_A"] is not None and initial_geometry["min_distance_A"]<.50:
        raise ValueError("native refinement collision before MLIP")
    start=time.monotonic()
    atoms=AseAtomsAdaptor.get_atoms(gauge)
    atoms.calc=get_calculator("S","cpu")[0]
    def ml(z):
        atoms.set_scaled_positions(x(z))
        val=atoms.get_potential_energy()
        f=atoms.get_forces()
        if not np.isfinite(val) or not np.isfinite(f).all():
            raise ValueError("nonfinite MLIP")
        return float(val),ker.T@(-f@L.T).ravel()
    trial=minimize(ml,native.x,method="L-BFGS-B",jac=True,
                   bounds=[(float(t)-.40,float(t)+.40) for t in native.x],
                   options=dict(maxiter=120,maxfun=180,gtol=2e-3,ftol=1e-10))
    xyz=x(trial.x)
    atoms.set_scaled_positions(xyz)
    forceS=atoms.get_forces()
    gs=Structure(L,s.species,xyz)
    atoms.calc=get_calculator("L","cpu")[0]
    valueL=atoms.get_potential_energy()/len(gs)
    if not np.isfinite(valueL):
        raise ValueError("nonfinite OAM-L")
    return gs,dict(gfn_converged=bool(native.success),gfn_message=str(native.message),gfn_iters=native.nit,
          gfn_eval=native.nfev,gfn_objective=native.fun,gfn_relation=initial_geometry["relation"],
          mlip_converged=bool(trial.success),mlip_message=str(trial.message),mlip_iters=trial.nit,mlip_eval=trial.nfev,
          mlip_projected_force_max=float(max(abs(trial.jac))),oam_s_maxf=float(max(np.linalg.norm(forceS,axis=1))),
          oam_l_energy_per_atom=float(valueL),mlip_seconds=time.monotonic()-start,
          max_abs_bound_slack=float(min(.40-abs(trial.x-native.x))))


def run_anchor(certpath):
    k=certpath.parent.name
    ans,starts,pts=[],[],[]
    identity=read(certpath)
    try:
        prior=[Structure.from_file(certpath.parent/name) for name in
               ("anchor_encoding_cell.cif","counterfactual_encoding_cell.cif")]
        enc=SLICES(graph_method="econnn",relax_model="none")
        s,g,stored,text,_=actual_encoder(prior[0],enc)
        t,h,stored_alt,_,_=actual_encoder(prior[1],enc)
        assert relation(g,h)[0]=="EQUIVALENT" and relation(stored,stored_alt)[0]=="EQUIVALENT"
        assert relation(g,stored)[0]=="EQUIVALENT" and gkeys(g)==gkeys(stored)
        assert tuple(s.species)==tuple(t.species)
        assert all(stable_number(q,a)==identity["group"] for q in (s,t) for a in (.01,.05))
        assert np.allclose(s.lattice.matrix,t.lattice.matrix,atol=1e-8,rtol=1e-8)
        a,sa,_=ds_record(s)
        b,sb,_=ds_record(t)
        assert a.hall_number==b.hall_number and label_pattern(sa)==label_pattern(sb)
        no_scale,_=matchers()
        assert not no_scale.fit(s,t)
        ker,hall,labels=free_subspace(s)
        delta=t.frac_coords-s.frac_coords
        delta-=np.rint(delta)
        delta-=delta.mean(axis=0)
        direction=EMAIL_REDACTED()
        assert np.max(abs(EMAIL_REDACTED())) < 2e-6
        es,terms=native_terms(s,text,g)
        assert len(terms["target"])==len(es)
    except Exception as exc:
        # The frozen 12 entries stay in the allocation ledger even on anchor validation failure.
        for block in (0,1):
            for index in range(6):
                ident=dict(anchor=k,index=index,seed_block=block,status="ANCHOR_OR_INVARIANCE_FAIL",
                           error=f"{type(exc).__name__}: {exc}")
                starts.append(ident)
                ans.append({**ident,"traceback":traceback.format_exc()})
        return ans,starts,pts
    for block in (0,1):
        seed=210321+block*10000+identity["cif_index"]
        rng=np.random.default_rng(seed)
        for index in range(6):
            center="anchor" if index<3 else "alternate"
            pick=(np.zeros_like(direction) if index<3 else direction)+rng.uniform(-.04,.04,len(direction))
            ident=dict(anchor=k,index=index,seed_block=block,PCG64_seed=seed,center=center)
            starts.append(dict(**ident,wyckoff_dof=ker.shape[1],parameters=jdump(pick),hall=hall,status="ALLOCATED"))
            try:
                startgeom=Structure(s.lattice,s.species,s.frac_coords+(ker@pick).reshape(-1,3))
                final,fit=near_solve(s,g,es,terms,ker,pick)
                fin,_,_=endpoints(final,g)
                ds,std,_=ds_record(final)
                same=ds.hall_number==hall and label_pattern(std)==labels
                sg_ok=all(stable_number(final,a)==identity["group"] for a in (.01,.05))
                fit_ok=bool(fit["mlip_converged"] and fit["mlip_projected_force_max"]<=.01)
                ok=fin["relation"]=="EQUIVALENT" and same and sg_ok and fit_ok and fit["oam_s_maxf"]<=.10                        and (fin["min_distance_A"] is None or fin["min_distance_A"]>=.50)
                ans.append(dict(**ident,**fit,**fin,wyckoff_match=same,sg_dual_tol=sg_ok,phase="CANDIDATE" if ok else "REJECTED"))
                pts.append((ident,startgeom.as_dict(),final.as_dict()))
            except Exception as exc:
                ans.append(dict(**ident,phase="FAIL",error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc()))
    return ans,starts,pts


def main():
    if not gate():
        print("D blocked by locked B gate")
        return
    root=P20/"multimodal_geometry_examples"/"constructed"
    keys=sorted(x for x in root.glob("*_X/certificate.json") if read(x)["GZSOMV_retained"])
    assert len(keys)==3
    with ProcessPoolExecutor(max_workers=3) as pool:
        src=list(pool.map(run_anchor,keys))
    ends=[q for a,_,_ in src for q in a]
    starts=[q for _,s,_ in src for q in s]
    structures={(q["anchor"],q["seed_block"],q["index"]): (initial,final) for _,_,p in src for q,initial,final in p}
    folder=OUT/"multistart_structures"
    folder.mkdir()
    for ident,(a,b) in structures.items():
        for label,fields in (("start",a),("end",b)):
            save(folder/("_".join(map(str,ident))+"_"+label+".json"),fields)
    result={}
    cmp=[]
    no_scale,with_scale=matchers()
    for k in (x.parent.name for x in keys):
        group=[r for r in ends if r["anchor"]==k and r.get("phase")=="CANDIDATE"]
        best=min([r["oam_l_energy_per_atom"] for r in group],default=None)
        valid=[]
        for q in group:
            q["delta_oam_l_vs_valid_min"]=q["oam_l_energy_per_atom"]-best
            q["passes_energy"]=q["delta_oam_l_vs_valid_min"]<=.10
            if q["passes_energy"]:
                valid.append(q)
        node=lambda q:(q["anchor"],q["seed_block"],q["index"])
        for a,b in combinations(valid,2):
            t,s=(Structure.from_dict(structures[node(q)][1]) for q in (a,b))
            eq=bool(no_scale.fit(t,s))
            cmp.append(dict(anchor=k,start_a=str(node(a)),start_b=str(node(b)),scale_free_equal=bool(with_scale.fit(t,s)),equal=eq))
        classes=[]
        for q in valid:
            s=Structure.from_dict(structures[node(q)][1])
            for cls in classes:
                if all(no_scale.fit(s,Structure.from_dict(structures[node(y)][1])) for y in cls):
                    cls.append(q)
                    break
            else:
                classes.append([q])
        result[k]=dict(candidates=len(group),strict_valid=len(valid),classes=len(classes),
                       in_both_blocks=sum(len({x["seed_block"] for x in c})==2 for c in classes),
                       arms=[dict(members=[list(node(q)) for q in c],energy_range=[min(q["oam_l_energy_per_atom"] for q in c),
                                   max(q["oam_l_energy_per_atom"] for q in c)]) for c in classes])
    store(OUT/"multistart_initial_conditions.csv",starts)
    store(OUT/"multistart_minima.csv",ends)
    store(OUT/"minimum_equivalence.csv",cmp or [{"status":"NO_VALID_PAIR"}])
    save(OUT/"D_summary.json",result)
    print(jdump(result))


if __name__=="__main__":
    main()
