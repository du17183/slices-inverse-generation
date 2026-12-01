"""Read all true/legally stoppable positions once, then run three frozen CPU models."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import DESIGN,HERE,ROOT,load,records,write
from models import STOI,build,setup,tensors

DATA=None
PREFIX=None


def collect(data):
    root=ROOT/"experiments/P18_graph_attention_cpu/data/shards"
    markers=defaultdict(list)
    numbers=Counter()
    for file in sorted(root.glob("*/prefix_labels.jsonl.gz")):
        with gzip.open(file,"rt") as d:
            for line in d:
                r=json.loads(line)
                group=r["group"]
                assert group in data
                eos=r["next_token"]=="<"
                legal=bool(r["native_eos"])
                c2=bool(r["c2_eos"])
                if not (eos or c2 or legal):
                    continue
                if eos:
                    assert r["consumed"]==len(data[group]["words"])
                assert not legal or c2
                markers[group].append((r["consumed"],int(eos),int(c2),int(legal)))
                numbers[(data[group]["split"],"true_eos")]+=int(eos)
                numbers[(data[group]["split"],"c2_allowed")]+=int(c2)
                numbers[(data[group]["split"],"native_allowed")]+=int(legal)
    assert len(markers)==len(data)
    assert all(sum(x[1] for x in p)==1 for p in markers.values())
    for group,rows in markers.items():
        assert len({r[0] for r in rows})==len(rows),group
        rows.sort()
    return markers,[dict(split=s,kind=k,count=v) for (s,k),v in sorted(numbers.items())]


@torch.inference_mode()
def worker(seed):
    start=time.monotonic()
    setup(DESIGN["workers"]["threads"])
    model,identity=build("joint",seed,"M1")
    eos=STOI["<"]
    cohort=sorted(DATA.values(),key=lambda r:len(r["words"]))
    per_group=[]
    f=HERE/f"data/eos_positions_seed{seed}.jsonl.gz"
    previous={r["group"]:r["eos_nll"] for r in
              load(ROOT/f"experiments/P21_condition_curriculum/data/frozen_joint_{seed}.json")["groups"]}
    error=0.
    with gzip.open(f,"xt",compresslevel=4) as out:
        for start_i in range(0,len(cohort),DESIGN["workers"]["batch"]):
            rows=cohort[start_i:start_i+DESIGN["workers"]["batch"]]
            x,y,systems,_,count=tensors(rows)
            attr=torch.tensor([[r["eform"],r["bandgap"]] for r in rows],dtype=torch.float32)
            z=model(x,prop=attr,sym=systems)[0]
            assert torch.isfinite(z).all()
            eos_logp=F.log_softmax(z,dim=-1)[...,eos]
            max_other=torch.cat((z[...,:eos],z[...,eos+1:]),dim=-1).amax(-1)
            margin=z[...,eos]-max_other
            top=(z.argmax(-1)==eos)
            log_not=torch.logsumexp(torch.cat((z[...,:eos],z[...,eos+1:]),dim=-1),dim=-1)-torch.logsumexp(z,dim=-1)
            for i,r in enumerate(rows):
                group=r["group"]
                obs=PREFIX[group]
                t,truth,c2,native=map(np.array,zip(*obs))
                assert int(count[i])-1==int(t[-1])==len(r["words"])
                conf=eos_logp[i,t].exp().numpy()
                pre=top[i,t].numpy()
                mar=margin[i,t].numpy()
                ll=-eos_logp[i,t].numpy()
                not_ll=-log_not[i,t].numpy()
                target_nll=np.where(truth,ll,not_ll)
                wrong=(pre!=truth)
                brier=(conf-truth)**2
                true=int(np.where(truth)[0][0])
                one=dict(group=group,split=r["split"],eos_nll=float(ll[true]),
                         eos_probability=float(conf[true]),eos_margin=float(mar[true]),
                         eos_brier=float(brier[true]),eos_wrong=int(wrong[true]))
                error=max(error,abs(one["eos_nll"]-previous[group]))
                for k,mask in (("native",native.astype(bool)),("c2",c2.astype(bool)),
                               ("native_continue",(native==1)&(truth==0)),
                               ("c2_continue",(c2==1)&(truth==0))):
                    one[f"{k}_count"]=int(mask.sum())
                    for label,series in (("prob",conf),("brier",brier),("error",wrong),("nll",target_nll)):
                        one[f"{k}_{label}"]=float(series[mask].mean()) if mask.any() else None
                per_group.append(one)
                for j,pos in enumerate(t):
                    v=dict(group=group,split=r["split"],t=int(pos),is_true_eos=int(truth[j]),
                           c2_allows=int(c2[j]),native_allows=int(native[j]),
                           eos_nll=float(ll[j]),binary_target_nll=float(target_nll[j]),
                           eos_probability=float(conf[j]),eos_margin=float(mar[j]),
                           brier=float(brier[j]),eos_is_top1=int(pre[j]),target_error=int(wrong[j]))
                    out.write(json.dumps(v,allow_nan=False)+"\n")
    assert error<5e-5 and not torch.cuda.is_initialized()
    write(f"data/eos_groups_seed{seed}.json",dict(checkpoint=identity,groups=per_group,
          maximum_abs_difference_vs_P21_true_eos_nll=error,seconds=time.monotonic()-start))
    return seed,len(per_group),error


def main():
    global DATA,PREFIX
    DATA=records()
    PREFIX,counts=collect(DATA)
    write("data/eos_legal_position_counts.json",counts)
    with ProcessPoolExecutor(max_workers=3) as pool:
        tasks=[pool.submit(worker,seed) for seed in DESIGN["seeds"]]
        for task in as_completed(tasks):
            print(task.result(),flush=True)
    print("PASS: native EOS head, all legal and actual-stop positions",flush=True)


if __name__=="__main__":
    main()
