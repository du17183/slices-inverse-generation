"""Use the same H1, frozen sampler and causal first-EOS boundaries across every arm."""
import argparse
import time
import torch

from arch46 import Replica
from constraints import Grammar
from kv import KVDecoder
from model27 import read_weight
from sample30 import decode,package,p16
from resources47 import device,guard
from study47 import DATA, PLAN, STOI, data, dump, root, sha, weight_path


@torch.inference_mode()
def main(arm,smoke=False):
    d=device()
    m=Replica("M0" if arm=="A0" else "M1" if arm=="A1" else "M3",42).eval()
    loc=root(arm)
    if smoke:
        n=PLAN["smoke_updates"]
        folder=root("engineering_smoke")/f"step_{n}"
        wp=folder/"model.pt"
        identity=data(folder/"identities.json")["model_sha"]
        loc=root("engineering_smoke")/"sampling"
    else:
        wp,identity,n=weight_path(arm)
    assert sha(wp)==identity
    stated=weight_path(arm)[0] if not smoke else wp
    assert stated==wp
    if arm!="A0" or smoke:
        m.load_state_dict(read_weight(wp),strict=True)
    m.to(d)
    loc.mkdir(parents=True,exist_ok=True)
    gram=Grammar(STOI)
    assert (p16.PLAN["t"],p16.PLAN["k"],p16.PLAN["p"],p16.PLAN["horizon"])==(.9,50,.9,415)
    ro=data(DATA/"roster.json")
    if smoke:
        ro=ro[:PLAN["smoke_requests"]]
        decs=("C0","C2")
    else:
        decs=next(c["decodes"] for c in data(DATA/"operation_order.json") if c["arm"]==arm)
    with m.deployment() as base:
        a,b,c=p16.p15.inputs(ro[:2],gram)
        seed=torch.Generator(device=d).manual_seed(470149)
        a=torch.cat([a,torch.randint(len(STOI),(2,31),device=d,generator=seed)],1)
        ref=base(a,prop=b,sym=c)[0]
        kv=KVDecoder(base)
        quick=torch.cat([kv(a[:,:i+1],b,c)[0] for i in range(a.shape[1])],dim=1)
        err=float((ref-quick).abs().max())
        assert err<=1e-4, err
        for op in decs:
            target=loc/op
            target.mkdir()
            records=[]
            clock=[]
            for start in range(0,len(ro),PLAN["gen_batch"]):
                guard()
                rows=ro[start:start+PLAN["gen_batch"]]
                rng=rows[0]["rng"]
                t=time.monotonic()
                ids,flags,receipt=decode(KVDecoder(base),gram,rows,rng,op)
                block=dict(id=f"P47:{arm}:{start}",rng=rng,task="eform",train_seed=None if arm=="A0" else 42,requests=rows)
                new=list(package(block,op,ids,flags,gram,identity,f"P47:{arm}"))
                for x, row in zip(new,rows,strict=True):
                    x.update(request_id=row["request_id"],crystal_group=row["crystal_group"],batch_id=row["batch_id"])
                    assert len(x["token_ids"])==415
                clock.append(dict(**receipt,elapsed=time.monotonic()-t,rng=rng))
                records.extend(new)
                dump(target/f"batch_{start:03d}.json",new)
            dump(target/"raw.json",records)
            endpoints=sum(x["readout_status"]=="OK" for x in records)
            if smoke and (endpoints==0 or (op=="C2" and endpoints<len(ro)/2)):
                raise RuntimeError(f"P47 smoke EOS path {op} {endpoints}/{len(ro)}")
            dump(target/"decode_timing.json",dict(seconds=sum(x["elapsed"] for x in clock),model_step=n,weight_sha=identity,
                    future_heads_called=False,kv_max_abs=err,raw_readout_ok=endpoints,blocks=clock,requests=len(ro)))
            print(arm,op,len(records),endpoints,flush=True)
    guard()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=(*PLAN["arms"],"A6T"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    main(a.arm,a.smoke)
