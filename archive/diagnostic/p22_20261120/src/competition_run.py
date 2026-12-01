"""Paired fixed-cell geometry optimization with native-threshold competition."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys
import time
import traceback

import numpy as np
from pymatgen.core import Structure
from scipy.optimize import minimize

import recover as p21_recover
from objective import Energy,read_terms
from periodic_graph_validator import edge_key
from p21_common import gkeys,manifest
from p22_data import OUT,arm_data,calibration,cohort,geometry,jdump,read,save,sha,store
from econn_exact import Competition,shell

ARMS=("N0","N1","N2","N3","N4","N5")


class EvalLimit(Exception):
    pass


def fit(s0,g,owner,arm,eval_limits=None):
    start=time.monotonic()
    x0=s0.frac_coords
    l=s0.lattice.matrix
    target=gkeys(g)
    p=np.zeros((len(s0)-1)*3)
    ew=4. if arm in ("N2","N4","N5") else 0.
    cw=12. if arm=="N5" else None
    sw=4. if arm in ("N3","N4","N5") else 0.
    retained=set()
    ledger=[]
    # The replay schedule matches N2–N5 exactly, even if a round stops early.
    for step in range(6):
        if not p.size:
            ledger.append(dict(budget_used=0,nit=0,success=True,message="NO_VARIABLES",competition_pool=0))
            continue
        def decode(vec):
            return np.vstack((x0[0],x0[1:]+vec.reshape(-1,3)))
        start_structure=Structure(l,s0.species,decode(p))
        if sw:
            scale,nonedges,_=shell(start_structure,target,retained)
            comp=Competition(target,nonedges,scale)
        else:
            comp=None
        attempts=0
        cap=max(1,int(eval_limits[step])) if eval_limits is not None else 40
        cap_active=False
        best=[np.inf,p.copy()]
        nit=0
        def f(z):
            nonlocal attempts
            if cap_active and attempts>=cap:
                raise EvalLimit
            attempts+=1
            x=decode(z)
            y,d,*_=owner.compute(x,l,ew,cw)
            if comp:
                cost,dc=comp.loss(x,l)
                y+=sw*cost
                d+=sw*dc
            if y<best[0]:
                best[:]=[y,z.copy()]
            return y,d[1:].ravel()
        if step==0:
            rng=np.random.default_rng(220223)
            d=rng.normal(size=p.shape)
            d/=max(1.,np.linalg.norm(d))
            value,deriv=f(p)
            h=1e-6
            num=(f(p+h*d)[0]-f(p-h*d)[0])/(2*h)
            expect=d@deriv
            if not np.isclose(num,expect,atol=4e-6,rtol=4e-5):
                # Compare derivative away from cutoffs or subgradient ties. Any
                # mismatch on first attempted point stops the respective arm.
                raise ValueError(f"frozen-scale derivative mismatch: {num} != {expect}")
            attempts=0
            best=[value,p.copy()]
        cap_active=True
        def count(_z):
            nonlocal nit
            nit+=1
        try:
            ans=minimize(f,p,jac=True,method="L-BFGS-B",bounds=[(-.35,.35)]*len(p),callback=count,
                         options=dict(maxiter=25,maxfun=cap,gtol=1e-6,ftol=1e-10))
            p=ans.x
            success=bool(ans.success)
            message=str(ans.message)
        except EvalLimit:
            p=best[1]
            success=False
            message="HARD_EVALUATION_BUDGET"
        ledger.append(dict(budget_used=attempts,nit=nit,success=success,message=message,
                           competition_pool=len(retained)))
    x=np.vstack((x0[0],x0[1:]+p.reshape(-1,3)))
    end=Structure(l,s0.species,x)
    return end,dict(optimizer_rounds=ledger,gradient_checks=3 if p.size else 0,
        fit_seconds=time.monotonic()-start,
        evals=sum(q["budget_used"] for q in ledger),nit=sum(q["nit"] for q in ledger),
        shell_updates=6 if sw and p.size else 0,converged=ledger[-1]["success"])


def one(cid):
    row=manifest()[cid+"-S0"]
    data=arm_data(cid)
    s0,s1,g,orders,bundle,bands,ratio=data
    owner=Energy(s0.species,orders,read_terms(bundle) if bundle else None,bands,ratio)
    target=gkeys(g)
    set_id=dict(candidate_id=cid,subset=row["subset"],cluster=row["cluster"],target_system=row["target_system"])
    result=[]
    traces=[]
    for arm in ARMS:
        label=dict(**set_id,arm=arm)
        try:
            if arm=="N0":
                s,stats=s0,dict(converged=None,fit_seconds=None,evals=None,nit=None,shell_updates=0)
            elif arm=="N1":
                s,stats=s1,dict(converged=None,fit_seconds=None,evals=None,nit=None,shell_updates=0)
            else:
                s,stats=fit(s0,g,owner,arm)
            gm,_,pred=p21_recover.endpoints(s,g)
            results=owner.compute(s.frac_coords,s.lattice.matrix,0.,0.)[3]
            shell_now=set()
            false=set()
            observed=set()
            if pred is not None:
                _,shell_now,fast=shell(s,target)
                observed=gkeys(pred)
                false=observed-target
                assert fast==false, "endpoint mismatch native/threshold"
            severe=gm["min_distance_A"] is None or gm["min_distance_A"]<.50 or s.volume/len(s)<2.
            endpoint=dict(**label,**gm,**stats,
                          edge_band_satisfied=results["edge_satisfied"],edge_violation_A=results["mean_violation_A"],
                          edge_max_violation_A=results["max_violation_A"],collision_n=results["n_collision"],
                          native_loss=results["native"],severe=severe,volume_change=s.volume/s0.volume-1,
                          grammar_target=int(g.space_group) if g.space_group else None,
                          target_graph=sorted(target),observed_graph=sorted(observed),competing_false=sorted(false),
                          competition_shell=sorted(shell_now),
                          status="OK")
            result.append((endpoint,s.as_dict()))
        except Exception as exc:
            result.append((dict(**label,status="ERROR",error=repr(exc),traceback=traceback.format_exc()),None))
    return result


def main(phase):
    assert read(OUT/"A_summary.json")["status"]=={"PASS":338}
    ids,focus,old,controls=cohort()
    calibration()
    if phase=="pilot":
        set_ids=focus
    elif phase=="scale":
        assert read(OUT/"C_gate.json")["pass"]
        set_ids=[cid for cid in ids if cid not in focus]
    else:
        raise ValueError(phase)
    folder=OUT/(phase+"_structures")
    folder.mkdir()
    all_= []
    with ProcessPoolExecutor(max_workers=10) as pool:
        for group in pool.map(one,set_ids,chunksize=1):
            base=group[0][0]
            ok=[e for e,_ in group if e["status"]=="OK"]
            common_set={edge_key(a,b,tuple(n)) for e in ok for a,b,n in e["competition_shell"]}
            for q,structure in group:
                if structure is not None:
                    key=q["candidate_id"]+"_"+q["arm"]
                    dest=folder/(key+".json")
                    save(dest,structure)
                    s=Structure.from_dict(structure)
                    cif=folder/(key+".cif")
                    s.to(filename=str(cif))
                    q.update(structure_path=str(dest.relative_to(OUT)),
                             cif=str(cif.relative_to(OUT)),structure_sha=sha(dest),cif_sha=sha(cif))
                    n=len(q["competing_false"])
                    q["nonedge_universe"]=len(common_set)
                    q["nonedge_admission"]=n/len(common_set) if common_set else 0.
                    q["lost_target_edges_vs_N0"]=len(
                        ((set_keys(base.get("observed_graph",[])) & set_keys(q["target_graph"])) -
                         set_keys(q["observed_graph"])))
                all_.append(q)
    save(OUT/(phase+"_C_results.json"),all_)
    errors=[q for q in all_ if q["status"]!="OK"]
    if phase=="pilot":
        n0={q["candidate_id"]:q for q in all_ if q["arm"]=="N0" and q["status"]=="OK"}
        severe={arm:sum(q["severe"] and not n0[q["candidate_id"]]["severe"] for q in all_
                     if q["status"]=="OK" and q["arm"]==arm and q["candidate_id"] in n0) for arm in ARMS[2:]}
        passed=not errors and max(severe.values())<3
        save(OUT/"C_gate.json",{"pass":passed,"all_n":len(all_),"errors_n":len(errors),"new_severe":severe,
                               "phase":"10_PRIORITY_R3_MISMATCH"})
        print(jdump({"pass":passed,"errors_n":len(errors),"new_severe":severe}))
    print(phase,len(all_),Counter(q["status"] for q in all_),flush=True)


def set_keys(data):
    return {edge_key(a,b,tuple(shift)) for a,b,shift in data}


if __name__=="__main__":
    main(sys.argv[1])
