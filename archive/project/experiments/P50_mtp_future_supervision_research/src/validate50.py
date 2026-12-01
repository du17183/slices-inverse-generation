"""H1-only validation on matching teacher-forced prefixes for all checkpoints."""
import sys

import torch
from torch.nn import functional as F

from data45 import batch
from factories50 import network
from model27 import read_weight
from resources50 import device, guard
from study50 import DATA, PLAN, data, dump, get, sha, weight
from validate49 import role_scores


@torch.inference_mode()
def run(arms):
    dev=device()
    rows=get("A_val")
    bins=data(DATA/"identity_lock.json")["reference_distances"]
    cuts=[bins["short_max"],bins["middle_max"]]
    for a in arms:
        guard()
        net=network(a)
        wp,identity,_=weight(a)
        assert sha(wp)==identity
        if a!="M0":
            net.load_state_dict(read_weight(wp),strict=True)
        net.to(dev).eval()
        result=[]
        with net.deployment() as m:
            for i in range(0,len(rows),PLAN["batch"]):
                many=rows[i:i+PLAN["batch"]]
                x,y,_,p,s,_=(v.to(dev) for v in batch(many))
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=m(x,prop=p,sym=s)[0].float()
                ell=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction="none").cpu()
                take=z.topk(5).indices
                f1=take[...,0].eq(y).cpu()
                f5=take.eq(y.unsqueeze(-1)).any(-1).cpu()
                for r,l,b,c,d in zip(many,ell,f1,f5,y.ne(-100).cpu(),strict=True):
                    result.append(dict(group=r["group"],H1=role_scores(r,l,b,c,d,1,cuts)))
        dump(DATA/f"validation_{a}.json",result)
        print(a,len(result),flush=True)
        del net,m


if __name__=="__main__":
    run(sys.argv[1:])
