"""Aggregate paired, grouped replay diagnostics with shared group draws across training seeds."""
import json
from pathlib import Path

import numpy as np

import read_history as h
from replay import p46_universe, metrics_for


def main():
    rows=json.loads((h.HERE/"data/replays.json").read_text())
    splits=json.loads((h.HERE/"data/splits.json").read_text())["P46_crystal_groups"]
    groups=sorted(g for g,k in splits.items() if k=="test")
    index={g:i for i,g in enumerate(groups)}
    boxes,_,_,_=h.p46()
    keep={(r["seed"],r["decoder"],r["policy"]):r for r in rows if
          r["dataset"]=="P46_heldout_fixed_cpu_queue" and r["budget_fraction"]==.5 and "selected" in r}
    draws=np.random.default_rng(58025).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)>0
    result=[]
    for dec in h.DECODERS:
        for a,b in (("B5","B3"),("B6","B3"),("B5","B4"),("B5","B0")):
            left=np.zeros(len(draws),int)
            right=np.zeros(len(draws),int)
            pa=pb=0
            for seed in h.SEEDS:
                u,_=p46_universe(boxes[seed,dec])
                x,y=keep[seed,dec,a],keep[seed,dec,b]
                pa+=x["unique"];pb+=y["unique"]
                for i,w in enumerate(draws):
                    l=[k for k in x["selected"] if w[index[u["groups"][k]]]]
                    r=[k for k in y["selected"] if w[index[u["groups"][k]]]]
                    left[i]+=metrics_for(l,u)["unique"]
                    right[i]+=metrics_for(r,u)["unique"]
            delta=left-right
            d=delta[right>0]/right[right>0]
            result.append(dict(decoder=dec, comparison=f"{a}-{b}",left=pa,right=pb,difference=pa-pb,
                relative=pa/pb-1,ci95_conditional=np.quantile(delta,[.025,.975]).tolist(),
                relative_ci95_conditional=np.quantile(d,[.025,.975]).tolist(),shared_group_n=len(groups),
                eligible_for_gpu_gate=False))
    h.json_out("data/paired_p46_aggregates.json",result)
    print(len(result),flush=True)


if __name__=="__main__":
    main()
