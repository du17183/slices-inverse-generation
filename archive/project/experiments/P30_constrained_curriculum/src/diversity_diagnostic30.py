"""Exploratory size-matched diagnosis; never changes the frozen diversity gate."""
from collections import Counter
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from io30 import A,HERE,dump,read
from mbr28 import fingerprint


def group(r):
    return (r["task"],r["train_seed"])


def subsets(arm,state):
    kept=set(state[arm]["unique_ids"])
    frame=[r for r in read(A/"runs"/arm/"outcomes.json") if r["sample_id"] in kept]
    return frame


def geometry(rr):
    structures=[Structure.from_dict(read(Path(r["evidence_dir"])/r["structure_json"])) for r in rr]
    rdf,comp,volume=map(np.asarray,zip(*(fingerprint(st) for st in structures)))
    lv=np.log(volume)
    result=[1.-np.clip(rdf@rdf.T,0,1),1.-np.clip(comp@comp.T,0,1),
            1.-np.exp(-abs(lv[:,None]-lv))]
    meta=dict(n=len(rr),size_median=float(np.median([len(st) for st in structures])),
              size_iqr=list(map(float,np.quantile([len(st) for st in structures],[.25,.75]))),
              volume_per_atom_median=float(np.median(volume)),components=statistic(result,np.arange(len(rr))))
    return result,meta


def statistic(arr,indices):
    i,j=np.triu_indices(len(indices),1)
    a,b=indices[i],indices[j]
    parts=[float(x[a,b].mean()) for x in arr]
    return [*parts,float(np.dot(parts,(.75,.15,.10)))]


def main():
    a=read(HERE/"data/A_statistics.json")["metrics"]
    many={}
    dist={}
    rr={}
    for arm in ("C0","C2"):
        rr[arm]=subsets(arm,a)
        dist[arm],many[arm]=geometry(rr[arm])
    want=Counter(map(group,rr["C0"]))
    pools={g:np.array([j for j,r in enumerate(rr["C2"]) if group(r)==g]) for g in want}
    assert all(len(pools[k])>=n for k,n in want.items())
    seed=3011227001
    rng=np.random.default_rng(seed)
    b=[]
    for _ in range(2000):
        selected=np.concatenate([rng.choice(pools[k],n,replace=False) for k,n in sorted(want.items())])
        b.append(statistic(dist["C2"],selected))
    b=np.asarray(b)
    result=dict(scope="exploratory after outcomes; no effect on .90 preregistered guard",
      reference=many,draws=len(b),seed=seed,metrics=["RDF","composition","volume","weighted combination"],
      C2_downsampled=dict(count=len(rr["C0"]),median=np.median(b,axis=0).tolist(),
                          empirical_range=np.quantile(b,[.025,.975],axis=0).T.tolist()),
      requested_by_task_seed={f"{k[0]}:{k[1]}":v for k,v in want.items()})
    dump(HERE/"data/A_diversity_size_matched.json",result)
    print(result,flush=True)

if __name__=="__main__":
    main()
