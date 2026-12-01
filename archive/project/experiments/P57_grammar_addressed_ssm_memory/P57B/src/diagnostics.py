"""CPU-only auxiliary readouts. Endpoints come from locked held-out inputs."""
import os
from collections import defaultdict
import math

import torch

from data45 import batch
from slices.core import SLICES

from common import ARMS, DATA, PLAN, RUNS, dump, read
from gasrm57b import batch_route, model_for
from prepare import rows_for


@torch.inference_mode()
def retrieval():
    rows=rows_for("A_val")
    results={}
    for arm in ("A2","A3"):
        file=RUNS/arm/"step_2000/model.pt"
        if not file.is_file():
            continue
        m=model_for(arm,"cpu",file).eval()
        captured=[]
        hook=m.base.linear.register_forward_hook(lambda _,args,out:captured.append(out[:,1:]))
        obs=[]
        try:
            for start in range(0,len(rows),PLAN["batch"]):
                r=rows[start:start+PLAN["batch"]]
                x,y,roles,p,s,_=batch(r)
                m.base(x,prop=p,sym=s)
                z=m.adapter.dn(captured.pop())
                decl,query=batch_route(r,x.shape[1],"cpu")
                bank=z.gather(1,decl.clamp(0,z.shape[1]-1)[...,None].expand(-1,-1,z.shape[-1]))
                valid=(decl[:,None,:]>=0)&(decl[:,None,:]<torch.arange(z.shape[1])[None,:,None])
                scores=torch.bmm(z,bank.transpose(1,2))/math.sqrt(z.shape[-1])
                weights=scores.masked_fill(~valid,-10000.).softmax(-1)
                for i,row in enumerate(r):
                    for t,q in enumerate(row["query"][:x.shape[1]]):
                        if q<0 or t>=len(row["age"]):
                            continue
                        assert row["roles"][t]==3
                        eligible=bool(valid[i,t,q])
                        if arm=="A2":
                            slot=int(weights[i,t].argmax())
                            mass=float(weights[i,t,q])
                        else:
                            slot=q if eligible else -1
                            mass=float(eligible)
                        obs.append(dict(group=row["group"],position=t,V_span=row["age"][t],U_address=q,
                             selected=slot,mass=mass,address_valid=eligible,match=slot==q))
        finally:
            hook.remove()
        def reduce(o):
            return dict(n=len(o),invalid=sum(not t["address_valid"] for t in o),
                correct=sum(t["match"] for t in o),average_mass=sum(z["mass"] for z in o)/len(o) if o else None)
        results[arm]={"all":reduce(obs),"V_long":reduce([e for e in obs if e["V_span"]>128]),"rows":obs}
        del m
    dump(DATA/"retrieval_diagnostics.json",results)


def registrations():
    finder=SLICES(relax_model="none")
    results={}
    for arm in ARMS:
        for d in ("C0","C2"):
            loc=RUNS/arm/d
            p=loc/"outcomes.json"
            if not p.exists():
                continue
            raw=read(p)
            symbols,normal,cif=set(),set(),set()
            failures=[]
            for r in raw:
                if r.get("slices"):
                    symbols.add(r["slices"])
                if r.get("parse_ok"):
                    try:
                        normal.add(finder.get_canonical_SLICES(r["slices"],strategy=4))
                    except Exception as e:
                        failures.append([r["request_id"],type(e).__name__,str(e)])
                if r.get("structure_json"):
                    path=loc/"reconstruction"/r["structure_json"]
                    cif.add(path.with_suffix(".cif").read_bytes())
            results[f"{arm}:{d}"]=dict(unique_strings=len(symbols),normalized_strings=len(normal),
                distinct_cif_bytes=len(cif),distinct_reconstruction_classes=sum(r["unique"] for r in raw),
                normalizer_failures=failures)
    dump(DATA/"representation_counts.json",results)


if __name__=="__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(1)
    retrieval()
    registrations()
