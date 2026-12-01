"""Fixed paired decode on the frozen P30 masks and P28 readout."""
import argparse
import os
import time

import torch

from data44 import *
from gpu44 import Resource
from model27 import model, read_weight
from constraints import Grammar
from kv import KVDecoder
from sample30 import decode, package, p16


def main(arm):
    res=Resource()
    res.check(require_empty=True)
    root=HERE/"runs"/arm
    assert (root/"train_complete.json").exists()
    weights=root/"conditional/model.pt"
    identity=sha(weights)
    assert identity==data(root/"train_complete.json")["weight_sha"]
    outset=time.time()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==res.uuid and torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")==res.uuid.removeprefix("GPU-")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    m=model().eval()
    m.load_state_dict(read_weight(weights),strict=True)
    m.cuda()
    roster=data(D/"evaluation_roster.json")
    sigma=LOCK["normalization"]
    def conditioning(rows):
        return [dict(r,condition={"formation_energy_per_atom":(PLAN["target"]-sigma["mean"])/sigma["sd"]}) for r in rows]
    g=Grammar(STOI)
    assert p16.PLAN["t"]==.9 and p16.PLAN["k"]==50 and p16.PLAN["p"]==.9 and p16.PLAN["horizon"]==415
    with torch.inference_mode():
        x,p,s=p16.p15.inputs(conditioning(roster[:2]),g)
        rng=torch.Generator(device=x.device).manual_seed(440420)
        x=torch.cat((x,torch.randint(len(STOI),(2,31),generator=rng,device=x.device)),dim=1)
        ref=m(x,prop=p,sym=s)[0]
        cached=KVDecoder(m)
        result=torch.cat([cached(x[:,:i+1],p,s)[0] for i in range(x.shape[1])],dim=1)
        err=float((ref-result).abs().max())
        assert err<=1e-4,err
        del result,ref,cached
    by={dec:[] for dec in ("C0","C2")}
    clocks={k:[] for k in by}
    for off in range(0,128,PLAN["sampling_batch"]):
        part=roster[off:off+PLAN["sampling_batch"]]
        seed=part[0]["sampling_seed"]
        assert all(r["sampling_seed"]==seed for r in part)
        for dec in (("C0","C2") if (off//PLAN["sampling_batch"])%2==0 else ("C2","C0")):
            res.check()
            path=root/dec
            path.mkdir(exist_ok=True)
            batch_start=time.monotonic()
            ids,logs,clock=decode(KVDecoder(m),g,conditioning(part),seed,dec)
            packer=dict(id=f"batch{off//PLAN['sampling_batch']:02d}",rng=seed,task="eform",
                        train_seed=SEED,requests=part)
            packed=list(package(packer,dec,ids,logs,g,identity,f"P44:{arm}"))
            for o,r in zip(packed,part,strict=True):
                o.update(crystal_group=r["crystal_group"],request_id=r["request_id"],batch_id=r["batch_id"],
                         raw_token_ids=o["token_ids"],content_tokens=o["first_eos"],
                         condition_model=conditioning([r])[0]["condition"])
            torch.cuda.synchronize()
            clock.update(batch_id=part[0]["batch_id"],rows=len(packed),
                         wall_with_pack_s=time.monotonic()-batch_start,
                         peak_allocated=torch.cuda.max_memory_allocated())
            clocks[dec].append(clock)
            by[dec].extend(packed)
            dump(path/f"{off:03d}.json",packed)
            dump(path/f"{off:03d}_timing.json",clock)
            print("P44 decoded",arm,dec,off,len(ids),round(clock["wall_with_pack_s"],2),flush=True)
    for dec in by:
        assert len(by[dec])==128 and len({r["request_id"] for r in by[dec]})==128
        dump(root/dec/"raw.json",by[dec])
        dump(root/dec/"decode_timing.json",dict(kv_parity_max=err,blocks=clocks[dec],
             gpu_decode_s=sum(x["wall_with_pack_s"] for x in clocks[dec])))
    res.check()
    dump(root/"sample_complete.json",dict(arm=arm,wall_s=time.time()-outset,cumulative_s=res.elapsed(),endpoint_count=256))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=ARMS)
    main(p.parse_args().arm)
