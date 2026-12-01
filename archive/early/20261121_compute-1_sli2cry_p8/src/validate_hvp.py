"""Independent FP64 second-order validation, eigen benchmarks and branch controls."""
from collections import Counter
import math
import time

import numpy as np

from common8 import P8,P7,Stage2,SPEC,context_file,csvout,delta_metrics,jsonl,read_json,seed_for,sources,write_json
from hvp8 import Face,TorchScalar,lance,power,BranchError


def operator_study(identity,face):
    rng=np.random.default_rng(seed_for("ritz:"+identity))
    rows=[];hist=[]
    if not face.dim:
        return [],[]
    face.counts.clear()
    t=time.perf_counter()
    try:
        H=face.dense()
    except BranchError as ex:
        return [dict(case=identity,method="dense",status=str(ex),wall_s=time.perf_counter()-t,dim=face.dim,HVP=face.counts["HVP"])],[]
    true,vecs=np.linalg.eigh(H)
    rows.append(dict(case=identity,method="dense",status="OK",lam=float(true[0]),residual=0.0,
                     error=0.0,wall_s=time.perf_counter()-t,dim=face.dim,HVP=face.counts["HVP"],iterations=face.dim,
                     explicit_negative=bool(true[0]<-1e-6)))
    for method in ("lanczos","power","random_Rayleigh"):
        face.counts.clear()
        t=time.perf_counter()
        try:
            if method=="lanczos":
                q=lance(face.product,face.dim,rng)
                lam,d,err,k=(q[key] for key in ("theta","direction","residual","iterations"))
                hist.append(dict(case=identity,trace=q["trace"],direction=d.tolist()))
            elif method=="power":
                lam,d,k,err=power(face.product,face.dim,rng,min(face.dim,16))
            else:
                candidates=[]
                for _ in range(min(face.dim,16)):
                    d0=rng.normal(size=face.dim);d0/=np.linalg.norm(d0)
                    q0=face.product(d0);l0=float(d0@q0)
                    candidates.append((l0,d0,float(np.linalg.norm(q0-l0*d0))))
                lam,d,err=min(candidates,key=lambda x:x[0]);k=len(candidates)
            rows.append(dict(case=identity,method=method,status="OK",lam=lam,residual=err,
                      residual_dense=float(np.linalg.norm(H@d-lam*d)),error=abs(lam-true[0]),
                      wall_s=time.perf_counter()-t,dim=face.dim,HVP=face.counts["HVP"],iterations=k,
                      explicit_negative=bool(true[0]<-1e-6),
                      prediction_negative=bool(lam<-1e-6),vector=d.tolist()))
        except BranchError as ex:
            rows.append(dict(case=identity,method=method,status=str(ex),dim=face.dim,HVP=face.counts["HVP"],wall_s=time.perf_counter()-t))
    return rows,hist


def evaluation():
    import torch
    torch.set_num_threads(1)
    root=read_json(P8/"root_cause/reproduction_receipt.json")
    assert root["status"]=="PASS"
    reference=read_json(P7/"root_cause/summary.json")
    source=sources()
    group={s:list(jsonl(context_file(s))) for s in ("cal","val","p6_48")}
    samples=[]
    for name in ("cal","val"):
        chosen=sorted(group[name],key=lambda q:seed_for(name+q["id"]))[:10]
        for z in chosen:
            c=Stage2(z["input"],source[z["id"]]["SLICES"])
            rng=np.random.default_rng(seed_for(z["id"]))
            samples.extend([(z["id"],"interior",c,c.lo+(c.hi-c.lo)*rng.uniform(.2,.8,len(c.x0))),
                            (z["id"],"native_endpoint",c,np.asarray(z["input"]["end"]))])
    for name in ("mp-998786","mp-754178"):
        z=next(q for q in group["p6_48"] if q["id"]==name)
        c=Stage2(z["input"],source[name]["SLICES"])
        if name=="mp-998786":
            samples.append((name,"analytic_saddle",c,np.asarray(reference["rows"]["A1"][0]["solver_x"])))
        else:
            w=c.hi-c.lo
            samples.extend([(name,"floor_initial",c,c.x0),
                            (name,"floor_near_native",c,np.clip(z["input"]["end"],c.lo+.001*w,c.hi-.001*w))])
    rows=[];spectra=[];hist=[]
    for name,state,c,x in samples:
        face=Face(c,x)
        if not face.dim:
            rows.append(dict(id=name,state=state,status="NO_FREE_COORDINATE",dim=0));continue
        ad=TorchScalar(c)
        rng=np.random.default_rng(seed_for("hvp:"+name+state))
        for i in range(4):
            z=rng.normal(size=face.dim);z/=np.linalg.norm(z)
            try:
                c3=time.perf_counter();ad_hv,ad_value=ad.hvp(face,z);cpuad=time.perf_counter()-c3
                parity=bool(np.isclose(c.value(x),ad_value,rtol=1e-10,atol=1e-8))
                record={"id":name,"state":state,"direction":i,"dim":face.dim,"value_parity":parity,
                        "rayleigh_ad":float(z@ad_hv),"AD_wall_s":cpuad}
                for method,h in (("forward",3e-5),("central",3e-5),("central_half",1.5e-5)):
                    t=time.perf_counter()
                    got=face.product(z,h,"forward" if method=="forward" else "central")
                    elapsed=time.perf_counter()-t
                    extra=delta_metrics(got,ad_hv)
                    for k,v in extra.items():
                        record[method+"_"+k]=v
                    record[method+"_rayleigh"]=float(got@z)
                    record[method+"_wall_s"]=elapsed
                for h,tag in ((3e-4,"coarse"),(1e-4,"fine")):
                    try:
                        record["scalar_"+tag]=face.scalar_reference(z,h)
                    except BranchError:
                        record["scalar_"+tag]=None
                ql=record["central_half_cosine"]
                isfloor=state.startswith("floor")
                valid=(parity and record["central_half_relative_l2"]<=SPEC["direction"]["hvp_relative_gate"] and
                       (ql is None or ql>=SPEC["direction"]["hvp_cosine_gate"]))
                record["status"]="FLOOR_ILL_CONDITIONED" if isfloor else "PASS" if valid else "FAIL"
                rows.append(record)
            except BranchError as ex:
                rows.append(dict(id=name,state=state,direction=i,dim=face.dim,status="UNVERIFIED_BRANCH",
                                 detail=str(ex),AD_local_quotient=float(z@ad_hv)))
        if state in ("analytic_saddle","native_endpoint","floor_initial"):
            e,t=operator_study(name+":"+state,Face(c,x))
            spectra.extend(e);hist.extend(t)
    # Synthetic ± repeated spectral cases detect power's sign mistake and handle zero mode.
    synth=[]
    for coeff in ([-2.,4.,7.],[-1.,-1.,3.],[0.,0.,1.],[1.,3.,5.]):
        H=np.array(coeff)
        rng=np.random.default_rng(10)
        got=lance(lambda x:H*x,len(coeff),rng)
        assert abs(got["theta"]-min(coeff))<1e-9
        synth.append({"diagonal":coeff,"ritz":got["theta"],"residual":got["residual"],
                      "ordinary_power_quotient":power(lambda x:H*x,len(coeff),rng,16)[0]})
    csvout(P8/"hvp/hvp_validation.csv",rows)
    csvout(P8/"hvp/lanczos_results.csv",spectra)
    write_json(P8/"hvp/ritz_iterations.json",hist)
    count=dict(Counter(r["status"] for r in rows))
    truth=next(r for r in spectra if r["case"]=="mp-998786:analytic_saddle" and r["method"]=="dense")
    fast=next(r for r in spectra if r["case"]=="mp-998786:analytic_saddle" and r["method"]=="lanczos")
    go=count.get("FAIL",0)==0 and count.get("PASS",0)>=120 and truth["lam"]<-1 and fast["error"]<1e-4
    write_json(P8/"hvp/gate.json",{"status":"PASS" if go else "STOP","rows":count,
        "synthetic":synth,"known_saddle_dense":truth,"known_saddle_lanczos":fast})
    print(count,go,flush=True)
    assert go

if __name__=="__main__":
    evaluation()

