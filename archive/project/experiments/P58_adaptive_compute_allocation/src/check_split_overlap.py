"""Supplemental sensitivity for generated endpoints shared by distinct reference queues."""
from collections import Counter, defaultdict

import numpy as np

import read_history as h
from replay import regress, scores


def check():
    cells,manifest,_,_=h.p46()
    split=h.group_split(r["crystal_group"] for r in manifest)
    index={r["sample_id"]:r for r in manifest}
    audit={}
    for dec in h.DECODERS:
        cells_here=[cells[s,dec] for s in h.SEEDS]
        rows=[r for c in cells_here for r in c["rows"]]
        m=[index[r["sample_id"]] for r in rows]
        stratum=np.array([split[r["crystal_group"]] for r in m])
        drop=np.zeros(len(rows),dtype=bool)
        counts=Counter()
        by_view=defaultdict(list)
        for i,z in enumerate(m):
            by_view["terminal",tuple(z["observed_token_ids"])].append(i)
            if z["parser"]["active"]:
                by_view["active64",tuple(z["prefix_tokens"])].append(i)
        for (kind,_),members in by_view.items():
            sides=set(stratum[members])
            if "train" in sides and len(sides)>1:
                counts[kind+"_train_vs_heldout_exact_tokens"]+=1
                for i in members:
                    if stratum[i]=="train":
                        drop[i]=True
        for j,c in enumerate(cells_here):
            for a,b in c["matching"]["pairs"]:
                ii=[500*j+a,500*j+b]
                zz=set(stratum[ii])
                if "train" in zz and len(zz)>1:
                    counts["cross_split_frozen_structure_pairs"]+=1
                    for i in ii:
                        if stratum[i]=="train":
                            drop[i]=True
        y=np.array([r["reasonable"] for r in rows])
        full=np.concatenate([c["rich"] for c in cells_here])
        short=np.concatenate([c["x"] for c in cells_here])
        # The rich state has 5 simple + 6 state + 5 triples. The entropy
        # block is the second triple. Remove features from explicit C2 policy.
        no_pressure=full[:,[0,1,2,3,4,5,6,7,10,14,15,16]]
        pred={}
        hold=stratum=="test"
        for label,x in (("simple",short),("without_c2_pressure",no_pressure),("rich",full)):
            pred[label]={}
            for name,tr in (("original",stratum=="train"),("purged",(stratum=="train")&~drop)):
                p,_=regress(x[tr],y[tr],x[hold])
                pred[label][name]=dict(train_n=int(tr.sum()),**scores(p,y[hold]))
        audit[dec]=dict(counts=counts,excluded_train_n=int(drop.sum()),test_prediction=pred)
    h.json_out("data/split_overlap_sensitivity.json",audit)
    print(audit,flush=True)


if __name__=="__main__":
    check()
