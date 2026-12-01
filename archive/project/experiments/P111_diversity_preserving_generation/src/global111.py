"""Cross-target descriptors, kept separate from same-composition inference."""
from collections import Counter
from io111 import *
import numpy as np

def main():
    f=D/"test"
    raw=read(f/"pools.json")
    lookup={r["id"]:r for q in raw for r in q["rows"]}
    all_=read(f/"selections.json")
    result=[]
    with np.load(f/"fingerprints.npz",allow_pickle=False) as tape:
        ids={k:i for i,k in enumerate(tape["structure_sha"])}
        pdf,es,vol=tape["rdf"],tape["element"],tape["volume"]
        for method in ("D0","D1","D2","D3","D4"):
            groups=[r for r in all_ if r["method"]==method and r["K"]==(1 if method=="D0" else 8)]
            # One occurrence per geometric endpoint, within each target and RNG block.
            picked=[]
            for b in groups:
                q={}
                for k in b["selected_ids"]:
                    r=lookup[k]
                    if r["valid"] and r["geom_sha"] in ids:q.setdefault(r["e3"],r)
                picked.extend(q.values())
            at=[ids[r["geom_sha"]] for r in picked]
            a,b,c=pdf[at],es[at],np.log(vol[at])
            dist=1-np.clip(.75*(a@a.T)+.15*(b@b.T)+.10*np.exp(-np.abs(c[:,None]-c[None,:])),0,1)
            xx,yy=np.triu_indices(len(at),1)
            comp=np.array([r["composition"] for r in picked])
            mask=comp[xx]!=comp[yy]
            pres=(b>0).astype(np.int16)
            shared=pres@pres.T
            counts=pres.sum(1)
            jde=1-shared[xx,yy]/(counts[xx]+counts[yy]-shared[xx,yy])
            result.append(dict(method=method,valid_e3_occurrences=len(at),same_comp_pairs=int((~mask).sum()),
               cross_comp_pairs=int(mask.sum()),average_distance=float(dist[xx,yy].mean()),cross_composition_geometry=float(dist[xx[mask],yy[mask]].mean()),
               element_set_Jaccard=float(jde.mean()),distinct_compositions=len(set(comp)),material_output_per_composition=dict(Counter(comp))))
    emit(f/"global_distances.csv",result)
if __name__=="__main__":main()
