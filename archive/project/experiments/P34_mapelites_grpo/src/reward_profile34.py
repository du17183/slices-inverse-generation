"""Reward variance subgroup table and condition-cluster bootstrap."""
from collections import defaultdict
import json
import numpy as np
from io34 import DATA,read,csv_out,rng

def aggregate():
    out=[]
    for stage in ("fresh","historical"):
        source=read(DATA/f"{stage}_reward_groups.json")
        for dim in ("all","system","seed","checkpoint","exact_condition"):
            groups=defaultdict(list)
            for z in source:
                if dim=="all":
                    key="all"
                elif dim=="exact_condition":
                    key=json.dumps([z["checkpoint"],z["system"],z["target"]],sort_keys=True)
                else:
                    key=z[dim]
                groups[z["mode"],z["n"],key].append(z)
            for (m,n,key),v in sorted(groups.items()):
                do=defaultdict(list)
                for x in v:
                    do[json.dumps([x["checkpoint"],x["system"],x["target"]],sort_keys=True)].append(x["mixed"])
                blocks=np.array([[sum(row),len(row)] for row in do.values()])
                mx=sum(x["mixed"] for x in v)
                q=dict(stage=stage,mode=m,group_size=n,dimension=dim,level=key,groups=len(v),
                    unique_conditions=len(blocks),mixed=mx,mixed_fraction=mx/len(v),
                    mean_reward=float(np.mean([r["mean"] for r in v])),
                    mean_variance=float(np.mean([r["var"] for r in v])))
                if len(blocks)>=2:
                    boot=blocks[rng("reward_by",stage,dim,key,n).integers(0,len(blocks),size=(3000,len(blocks)))].sum(axis=1)
                    q["low"],q["high"]=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist()
                out.append(q)
    csv_out(DATA/"reward_group_strata.csv",out)
    print(len(out),"reward group strata")
if __name__=="__main__":
    aggregate()
