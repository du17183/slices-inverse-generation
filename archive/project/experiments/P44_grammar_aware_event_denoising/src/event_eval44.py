"""Auxiliary full masked NODE/EDGE recovery on the sealed validation view, CPU only."""
from collections import Counter
import os
import time

import torch

from data44 import *
from model27 import model, read_weight, unset_condition


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    records=list(external("B_external_validation"))
    event_ids={}
    for row in stream(splitpath("B_external_validation")):
        event_ids[row["group"]]=[(e[1],e[2],e[3]) for e in row["events"] if e[1] in ("NODE","EDGE")]
    metrics={}
    for arm in ARMS:
        t=time.monotonic()
        item=HERE/"runs"/arm/"pretrain/model.pt"
        assert sha(item)==data(item.parent/"training.json")["model_sha"]
        m=model().eval()
        m.load_state_dict(read_weight(item),strict=True)
        overall=Counter()
        per=[]
        with torch.inference_mode(),unset_condition(m):
            for i in range(0,len(records),PLAN["batch"]):
                part=records[i:i+PLAN["batch"]]
                x,y,p,s,_,_=batch(part,"M2",0)
                with torch.autocast("cpu",dtype=torch.bfloat16):
                    z=m(x,prop=p,sym=s)[0]
                pred=z.argmax(-1)
                for j,r in enumerate(part):
                    positions=r.arms["M2"]["positions"]
                    ys={a:b for a,b in zip(positions,(y[j]>=0).nonzero().squeeze(1).tolist(),strict=True)}
                    counts=Counter()
                    for kind,lo,hi in event_ids[r.group]:
                        if all(a in ys for a in range(lo,hi)):
                            matches=all(pred[j,ys[a]]==y[j,ys[a]] for a in range(lo,hi))
                            counts[kind+"_n"]+=1
                            counts[kind+"_exact"]+=int(matches)
                    overall.update(counts)
                    per.append(dict(group=r.group,**counts))
        vals=dict(overall)
        vals["event_exact"]=(vals["NODE_exact"]+vals["EDGE_exact"])/(vals["NODE_n"]+vals["EDGE_n"])
        vals["elapsed_cpu_wall_s"]=time.monotonic()-t
        metrics[arm]=vals
        dump(item.parent/"aux_full_event_cpu.json",dict(summary=vals,per_group=per))
        print(arm,vals,flush=True)
    dump(D/"aux_full_event_cpu.json",metrics)

if __name__=="__main__":
    main()
