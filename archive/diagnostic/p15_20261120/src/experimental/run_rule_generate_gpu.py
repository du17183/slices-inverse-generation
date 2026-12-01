"""Generate a paired clean-baseline and rules cohort with identical fixed forward budgets."""
import argparse
import configparser
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

from constrained_sampler import sample


TARGETS=((-2.,1.),(-1.,2.),(-2.,2.),(-1.,3.),(-1.,0.))
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--threads",type=int,default=24)
    a=ap.parse_args()
    if os.environ.get("P15_GPU_AUTHORIZED")!="1" or torch.cuda.device_count()!=1:
        raise ValueError("isolated authorized GPU entrypoint required")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    sys.path.insert(0,str(a.source.resolve()))
    from dataset import SliceDataset
    from model import MatterGPT,MatterGPTConfig
    params=configparser.ConfigParser()
    assert params.read(a.checkpoint.with_suffix(".ini"))
    config={k:int(v) for k,v in params["ModelParameters"].items()}
    vocab=json.loads(a.checkpoint.with_name("clean_vocab.json").read_text())["stoi"]
    assert config["block_size"]==415
    model=MatterGPT(MatterGPTConfig(**config)).eval()
    model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True),strict=True)
    model.to("cuda").eval()
    encoder=SliceDataset(None,[],vocab,415)
    inv={v:k for k,v in vocab.items()}
    results=[]
    a.out.mkdir()
    with (a.out/"rule_constrained_generation.jsonl").open("x",buffering=1) as f, (a.out/"batch_times.jsonl").open("x",buffering=1) as log:
        for c,target in enumerate(TARGETS):
            for batch in range(2):
                group=2*c+batch
                conditions=torch.tensor(target,device="cuda").repeat(20,1)
                labels=[SYSTEMS[(group*20+i)%7] for i in range(20)]
                sym=torch.stack([encoder._encode_crystal_system(x) for x in labels]).to("cuda")
                seed=1609200000+c*10+batch
                args=(conditions,sym,config["block_size"],seed)
                for arm in ("M0","M1") if group%2==0 else ("M1","M0"):
                    start=time.monotonic()
                    if arm=="M0":
                        torch.manual_seed(seed)
                        x=torch.full((len(labels),1),vocab[">"],dtype=torch.long,device="cuda")
                        token_ids=model.sample(x,args[2],temperature=.9,do_sample=True,top_k=50,
                                               top_p=.9,prop=conditions,sym=sym).tolist()
                        statuses=["NATIVE_FIXED_WINDOW"]*len(token_ids)
                    else:
                        token_ids,statuses=sample(model,vocab,*args,constrained=True,dtype="float32")
                    wall=time.monotonic()-start
                    log.write(json.dumps(dict(arm=arm,group=group,seed=seed,wall_seconds=wall,forward_calls=415))+"\n")
                    for item,(ids,status,system) in enumerate(zip(token_ids,statuses,labels,strict=True)):
                        raw=" ".join(inv[i] for i in ids).replace("<","").strip()
                        rec=dict(candidate_id=f"{arm}-{group*20+item:04}",pair_id=f"{group*20+item:04}",
                                 arm=arm,crystal_system=system,target_eform=target[0],target_bandgap=target[1],
                                 seed=seed,group=group,status=status,SLICES=raw,token_ids=ids,
                                 batch_wall_seconds=wall,time_per_request_s=wall/20)
                        f.write(json.dumps(rec,allow_nan=False)+"\n")
                        results.append(rec)
                    print(arm,group,seed,wall,flush=True)
    with (a.out/"rule_constrained_generation.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__=="__main__":
    main()
