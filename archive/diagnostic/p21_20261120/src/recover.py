"""Fixed-cell recovery pilot and prespecified scale-up."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import time
import traceback

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.optimize import minimize
from symmetry_contract import site_displacements
from slices.core import SLICES

from objective import Calibration,Energy,environment,nominal,read_terms
from p21_common import (OUT,P20,aligned_graph,degree,direct_graph,gkeys,graph_from_edges,jdump,manifest,native_fit,neighbors,
                        parse_text,primitive_status,read,rows,save,slot_keys,store,structure,vectors)
from periodic_graph_validator import edge_key
from periodic_relation import relation
from prepare_dataset import strict_hash,archive_index
from p19_common import P18 as P18ROOT

COMMON = None


def rank(name):
    return hashlib.sha256(("p21-pilot-v1:"+name).encode()).hexdigest()


def calibrate():
    edge_data=[]
    coll_data={}
    for row in manifest().values():
        if row["stage"]!="original":
            continue
        s=structure(row)
        g=direct_graph(s)
        t=aligned_graph(row)
        assert gkeys(g)==gkeys(t)
        edges=slot_keys(t)
        distances=np.linalg.norm(vectors(edges,s.frac_coords,s.lattice.matrix),axis=1)
        rad=nominal(t.symbols)
        deg=degree(t)
        cid=row["candidate_id"]
        for e,d in zip(edges,distances,strict=True):
            a,b,_=e
            local,pair=environment(t.symbols,deg,e)
            edge_data.append((cid,local,pair,d/(rad[a]+rad[b])))
        coll_data[cid]=[d/(rad[a]+rad[b]) for (a,b,_),d in neighbors(s,4.).items()]
    assert len(coll_data)==20
    return edge_data,coll_data


def new_arm_data(row):
    s0=structure(row)
    s1=structure(manifest()[row["candidate_id"]+"-S1"])
    decoder=SLICES(relax_model="none")
    decoder.from_SLICES(row["text"])
    offsets=np.asarray(row["source_graph_gauge"]["offsets"])
    es=[(int(i),int(j),tuple(map(int,n+offsets[i]-offsets[j])))
        for (i,j),n in zip(decoder.edge_indices,decoder.to_jimages,strict=True)]
    g=aligned_graph(row)
    assert {edge_key(*z) for z in es}==gkeys(g)
    cid=row["candidate_id"]
    bundle=native_fit(cid)
    cal=Calibration(*COMMON,omit=cid if row["subset"]=="control" else None)
    bands=cal.estimate(g.symbols,degree(g),es)
    return s0,s1,g,es,bundle,bands,cal.collision_ratio


def endpoints(s,g):
    near=neighbors(s,4.)
    dmin=min(near.values(),default=None)
    stress=SpacegroupAnalyzer(s,symprec=.01,angle_tolerance=5)
    sg=int(stress.get_space_group_number())
    system=stress.get_crystal_system()
    if dmin is not None and dmin <= 1e-8:
        return dict(relation="UNAVAILABLE_COINCIDENT_SITES",min_distance_A=dmin,volume_A3=s.volume,
                    sg=sg,crystal_system=system),near,None
    pred=direct_graph(s)
    left,right=gkeys(g),gkeys(pred)
    n=len(left & right)
    precision=n/len(right) if right else 0.
    recall=n/len(left)
    graph_match,proof=relation(g,pred,budget=3500,seconds=1.)
    pr,pi,components=primitive_status(pred)
    return dict(relation=graph_match,precision=precision,recall=recall,
                F1=(2*n/(len(left)+len(right))),n_matched=n,n_source=len(left),n_pred=len(right),
                certificate=proof,periodic_rank=pr,periodic_index=pi,components=components,min_distance_A=dmin,
                volume_A3=s.volume,sg=sg,crystal_system=system),near,pred


def system_frames(s):
    rotations=np.asarray(SpacegroupAnalyzer(s,symprec=.01,angle_tolerance=5).get_symmetry_dataset().rotations)
    g=s.lattice.metric_tensor
    if np.max(abs(np.swapaxes(rotations,1,2)@g@rotations-g)) > 2e-5:
        raise ValueError("metric point-group invariance not precise enough")
    basis=[]
    for i in range(3):
        for j in range(i,3):
            a=np.zeros((3,3))
            a[i,j]=a[j,i]=1.
            basis.append(np.mean(np.swapaxes(rotations,1,2)@a@rotations,axis=0).ravel())
    _,sv,vt=np.linalg.svd(basis,full_matrices=False)
    frames=vt[sv>1e-8].reshape(-1,3,3)
    return frames*(.38*np.min(np.linalg.eigvalsh(g))/np.sqrt(len(frames)))


def solve_coordinates(s0, owner, arm, kernel=None):
    ew=0. if arm=="RN" else 4.
    cw=12. if arm in ("R3","R3V","R3F") else None
    t=time.monotonic()
    x0=s0.frac_coords
    L=s0.lattice.matrix
    G=L@L.T
    frames=owner.frames
    dof=3*(len(s0)-1) if kernel is None else kernel.shape[1]
    max_row_weight=float(np.max(np.sum(np.abs(kernel),axis=1))) if dof and kernel is not None else 1.
    bound=.35/max(1.,max_row_weight)
    size=dof+len(frames)
    def decode(z):
        if kernel is None:
            return np.vstack((x0[0],x0[1:]+z[:dof].reshape(-1,3)))
        return x0+(kernel@z[:dof]).reshape(-1,3)
    if not size:
        return s0,dict(optimized=True,converged=True,iterations=0,evals=1,opt_message="NO_FREE_VARIABLES",fit_seconds=0.)
    def f(p):
        x=decode(p)
        if len(frames):
            L1=np.linalg.cholesky(G+np.einsum("i,ijk->jk",p[dof:],frames))
        else:
            L1=L
        y,g,m,_=owner.compute(x,L1,ew,cw)
        return y,np.r_[g[1:].ravel() if kernel is None else EMAIL_REDACTED(),m]
    fit=minimize(f,np.zeros(size),jac=True,method="L-BFGS-B",
                 bounds=[(-bound,bound)]*dof+[(-1.,1.)]*len(frames),
                 options=dict(maxiter=150,maxfun=240,gtol=1e-6,ftol=1e-10))
    x=decode(fit.x)
    if len(frames):
        L=np.linalg.cholesky(G+np.einsum("i,ijk->jk",fit.x[dof:],frames))
    fitted=Structure(L,s0.species,x)
    return fitted,dict(optimized=True,converged=bool(fit.success),iterations=fit.nit,evals=fit.nfev,
                       opt_message=str(fit.message),fit_seconds=time.monotonic()-t)


def validate_native(data):
    s0,_,_,es,bundle,bands,ratio=data
    owner=Energy(s0.species,es,read_terms(bundle) if bundle else None,bands,ratio)
    x=s0.frac_coords
    L=s0.lattice.matrix
    native=owner.compute(x,L,0.,None)[3]["native"]
    expected=None
    if bundle:
        args=list(bundle["kwargs"]["args"])
        args[-1]=np.asarray(args[-1])
        expected=SLICES(relax_model="none").func(np.asarray(bundle["x"]),*args)
        if not np.isclose(expected,native,rtol=1e-6,atol=1e-6):
            raise ValueError(f"native objective disagrees: {native} vs {expected}")
    rng=np.random.default_rng(210313)
    d=rng.standard_normal(x.shape)
    d-=d.mean(axis=0)
    d/=max(np.linalg.norm(d),1e-12)
    for w,c in ((0.,None),(4.,12.)):
        e,g,_,_=owner.compute(x,L,w,c)
        h=1e-6
        f0=owner.compute(x+h*d,L,w,c)[0]
        f1=owner.compute(x-h*d,L,w,c)[0]
        numerical=(f0-f1)/(2*h)
        analytic=(g*d).sum()
        if not np.isclose(numerical,analytic,rtol=2e-5,atol=2e-6):
            raise ValueError(f"gradient mismatch {numerical} vs {analytic}")
    return expected,native


def interval_conflicts(s0,es,bands):
    lattice=s0.lattice.matrix
    x=s0.frac_coords
    found=[]
    for k,((i,j,n),(lo,hi,*_)) in enumerate(zip(es,bands,strict=True)):
        dx=(x[j]-x[i]+n)@lattice
        d=float(np.linalg.norm(dx))
        if i==j:
            if d<lo-.02 or d>hi+.02:
                found.append(dict(edge=k,kind="FIXED_SELF_IMAGE_CONFLICT",radius_A=0.,dist_A=d,
                                  interval_A=[lo,hi]))
        else:
            span=.35 if i==0 or j==0 else .70
            dg=max(np.linalg.norm(np.array([a,b,c])*span@lattice)
                   for a in (-1,1) for b in (-1,1) for c in (-1,1))
            if d-dg>hi+.02 or d+dg<lo-.02:
                found.append(dict(edge=k,kind="TRUST_BOX_CERTIFIED_CONFLICT",radius_A=dg,dist_A=d,
                                  interval_A=[lo,hi]))
    return found


def converged_native(cid):
    from p21_common import P18
    file=P18/"geometry_manifest.json"
    strict_hash(file,P18ROOT,archive_index(P18ROOT))
    match=next(d for d in read(file) if d["candidate_id"]==cid).get("archive_native_fit_status",{})
    raw=match.get("convergence")
    return dict(converged=raw if isinstance(raw,bool) else None,native_stop_status=match,optimized=False)


def one(task):
    row, mode=task
    cid=row["candidate_id"]
    lab=dict(candidate_id=cid,subset=row["subset"],cluster=row["cluster"],target_system=row["target_system"])
    try:
        s0,s1,g,es,bundle,bands,ratio=data=new_arm_data(row)
        expected,actual=validate_native(data)
        terms=read_terms(bundle) if bundle else None
        fixed=Energy(s0.species,es,terms,bands,ratio)
        s0_conflicts=interval_conflicts(s0,es,bands)
        if mode=="variable_matched":
            trial=Energy(s0.species,es,terms,bands,ratio,system_frames(s0))
            ds=SpacegroupAnalyzer(s0,symprec=.01,angle_tolerance=5).get_symmetry_dataset()
            kernel=site_displacements(s0,ds)
            s_fix, fix_status=solve_coordinates(s0,fixed,"R3F",kernel)
            s, status=solve_coordinates(s0,trial,"R3V",kernel)
            arms=[("R3F",s_fix,fix_status),("R3V",s,status)]
        else:
            arms=[("R0",s0,dict(converged=None,optimized=False)),
                  ("R1",s1,converged_native(cid))]
            for arm in ("RN","R2","R3"):
                s,status=solve_coordinates(s0,fixed,arm)
                arms.append((arm,s,status))
        result, edge_table, graph_table = [], [], []
        deg=degree(g)
        target_keys=gkeys(g)
        multiplicities=Counter((i,j) for i,j,_ in target_keys)
        for arm,s,meta in arms:
            t=time.monotonic()
            record=dict(**lab,arm=arm,**meta)
            stage_metrics,near,pred=endpoints(s,g)
            d=fixed.compute(s.frac_coords,s.lattice.matrix,0.,0.)[3]
            known=dict(native_ref_loss=expected,native_ref_recomputed=actual,native_loss=d["native"],
                       edge_loss=d["edge_loss"],collision_loss=d["collision_loss"],collision_count=d["n_collision"],
                       edge_satisfied=d["edge_satisfied"],mean_violation_A=d["mean_violation_A"],
                       max_violation_A=d["max_violation_A"],nonedge_count=sum(e not in target_keys for e in near),
                       relative_volume_change=s.volume/s0.volume-1,
                       relative_gram_delta=float(np.linalg.norm(s.lattice.metric_tensor-s0.lattice.metric_tensor)/
                                                 np.linalg.norm(s0.lattice.metric_tensor)),
                       max_principal_strain=float(max(abs(np.linalg.svd(np.linalg.solve(s0.lattice.matrix,
                                                    s.lattice.matrix),compute_uv=False)-1))),
                       cell_abc_A=list(s.lattice.abc),cell_angles_deg=list(s.lattice.angles),
                       interval_conflicts=s0_conflicts,eval_seconds=time.monotonic()-t)
            result.append(dict(**record,**known,**stage_metrics,status="OK",structure=s.as_dict()))
            pred_edges=set() if pred is None else gkeys(pred)
            for k,((i,j,n),(lo,hi,support,num_cif,num_edge,weight),dist,v) in enumerate(zip(es,bands,d["distance"],d["violations"],strict=True)):
                key=edge_key(i,j,n)
                edge_table.append(dict(**lab,arm=arm,type="SOURCE_EDGE",i=i,j=j,n=jdump(n),edge_index=k,
                     element_pair="-".join(sorted((g.symbols[i],g.symbols[j]))),degree_a=deg[i],degree_b=deg[j],
                     edge_position="SELF_IMAGE" if i==j else "INTERCELL" if any(n) else "INTRACELL",
                     graph_pair_multiplicity=multiplicities[min(i,j),max(i,j)],
                     distance_A=dist,violation_A=v,low_A=lo,high_A=hi,support=support,
                     support_cifs=num_cif,support_edges=num_edge,weight=weight,econnn_found=key in pred_edges,
                     measured_crystal_system=stage_metrics.get("crystal_system"),edge_label_gauge="ARCHIVED_DECODER"))
            for (i,j,n),dist in near.items():
                if (i,j,n) in target_keys:
                    continue
                edge_table.append(dict(**lab,arm=arm,type="NEAR_CANDIDATE_NONEDGE",i=i,j=j,n=jdump(n),
                      element_pair="-".join(sorted((g.symbols[i],g.symbols[j]))),degree_a=deg[i],degree_b=deg[j],
                      edge_position="SELF_IMAGE" if i==j else "INTERCELL" if any(n) else "INTRACELL",
                      distance_A=dist,econnn_found=(i,j,n) in pred_edges,measured_crystal_system=stage_metrics.get("crystal_system"),
                      edge_label_gauge="ARCHIVED_DECODER"))
            graph_table.append(dict(**lab,arm=arm,**stage_metrics,
                target_edges=jdump(slot_keys(g)),extracted_edges=jdump(slot_keys(pred)) if pred is not None else ""))
        return result,edge_table,graph_table
    except Exception as error:
        return [dict(**lab,arm="ALL",status="ERROR",error=f"{type(error).__name__}: {error}",
                     traceback=traceback.format_exc())],[],[]


def collate(run, prefix):
    all_results, edges, graphs=[],[],[]
    folder=OUT/(prefix+"_structures")
    folder.mkdir()
    with ProcessPoolExecutor(max_workers=8) as pool:
        for entries,e,g in pool.map(one,run,chunksize=1):
            for q in entries:
                if "structure" in q:
                    dest=folder/(q["candidate_id"]+"_"+q["arm"]+".json")
                    save(dest,q.pop("structure"))
                    q["structure_path"]=str(dest.relative_to(OUT))
                all_results.append(q)
            edges.extend(e)
            graphs.extend(g)
    save(OUT/(prefix+"_results.json"),all_results)
    if edges:
        store(OUT/(prefix+"_edge_distance_distribution.csv"),edges)
    if graphs:
        store(OUT/(prefix+"_graph_recovery.csv"),graphs)
    print(prefix,len(all_results),Counter(q["status"] for q in all_results),flush=True)
    return all_results


def main(mode):
    global COMMON
    assert read(OUT/"A_summary.json")["mapping"].get("MAPPING_FAILURE",0)==0
    COMMON=calibrate()
    p20=rows(P20/"periodic_edge_mapping.csv")
    graph_status={r["candidate_id"]:r["graph_relation"] for r in p20
                  if r["stage"]=="S0" and r["comparison"] in ("SOURCE_TO_FIXED_STAGE","ALL")}
    eligible=[]
    degenerates=[]
    grouped=defaultdict(list)
    for row in manifest().values():
        if row["stage"]!="S0":
            continue
        if graph_status[row["candidate_id"]]=="UNAVAILABLE":
            degenerates.append(dict(candidate_id=row["candidate_id"],subset=row["subset"],cluster=row["cluster"],
                                    status="TECHNICAL_UNEVALUABLE_S0"))
        else:
            assert row["source_graph_gauge"]["status"]=="PROVEN"
            grouped[row["subset"],graph_status[row["candidate_id"]]=="EQUIVALENT"].append(row)
            eligible.append(row)
    assert len(eligible)==106 and len(degenerates)==14
    if mode=="pilot":
        cohort=sorted([r for rs in grouped.values() for r in sorted(rs,key=lambda r:rank(r["candidate_id"]))[:4]],
                      key=lambda r:r["candidate_id"])
        save(OUT/"pilot_ids.json",[r["candidate_id"] for r in cohort])
        store(OUT/"technical_unevaluable.csv",degenerates)
        calibration=Calibration(*COMMON)
        store(OUT/"calibration_bands.csv",[dict(level=k[0],key=jdump(k[1]),lower=v[0],upper=v[1],
                 n_CIF=v[2],n_edges=v[3],collision_ratio=calibration.collision_ratio) for k,v in calibration.bands.items()])
        q=collate([(r,mode) for r in cohort],"pilot")
        status=all(r["status"]=="OK" for r in q) and len(q)==5*len(cohort) and sum(
            not r["relation"].startswith("INCONCLUSIVE") for r in q)>len(q)/2
        save(OUT/"pilot_gate.json",dict(pass_gate=status,n=len(cohort),n_endpoints=len(q)))
        if not status:
            raise RuntimeError("pilot failed; no scale-up")
    elif mode=="scale":
        assert read(OUT/"pilot_gate.json")["pass_gate"]
        prior=set(read(OUT/"pilot_ids.json"))
        collate([(r,mode) for r in eligible if r["candidate_id"] not in prior],"expansion")
    elif mode=="variable_matched":
        q=read(OUT/"pilot_results.json")+read(OUT/"expansion_results.json")
        failures=[r for r in q if r["arm"]=="R3" and r.get("status")=="OK" and r["relation"]!="EQUIVALENT"]
        r0={r["candidate_id"]:r for r in q if r["arm"]=="R0"}
        compatible=[]
        refused=[]
        for r in failures:
            cid=r["candidate_id"]
            source=manifest()[cid+"-S0"]
            if r0[cid]["crystal_system"]!=source["target_system"]:
                refused.append(dict(candidate_id=cid,status="S0_TARGET_CRYSTAL_SYSTEM_MISMATCH"))
                continue
            try:
                geom=structure(source)
                system_frames(geom)
                ds=SpacegroupAnalyzer(geom,symprec=.01,angle_tolerance=5).get_symmetry_dataset()
                site_displacements(geom,ds)
            except ValueError as exc:
                refused.append(dict(candidate_id=cid,status=str(exc)))
                continue
            compatible.append(r)
        selected=sorted(compatible,key=lambda r:(not any(
            c["kind"]=="FIXED_SELF_IMAGE_CONFLICT" for c in r["interval_conflicts"]),rank(r["candidate_id"])))[:12]
        save(OUT/"variable_matched_selection.json",dict(selected=[r["candidate_id"] for r in selected],refused=refused,
            compatible_n=len(compatible),fixed_failures=len(failures)))
        collate([(manifest()[r["candidate_id"]+"-S0"],mode) for r in selected],"variable_matched")
    else:
        raise ValueError(mode)


if __name__=="__main__":
    import sys
    main(sys.argv[1])
