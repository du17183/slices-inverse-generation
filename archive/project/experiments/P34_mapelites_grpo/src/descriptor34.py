"""Train-only PCA geometry map and independent structural validation."""
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import math
from pathlib import Path
import warnings

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from io34 import A,DATA,P26,P27,P31,db,rows,digest,read,dump,rng,check_frozen
from mbr28 import fingerprint
from select31 import mean_frame

def vector(f):
    radial,_,v=f
    # Radial coordinates and log-volume only. Composition is excluded from PCA.
    return np.r_[radial,.3*np.log(v)]

def calc(row):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s=Structure.from_str(row["CIF"],fmt="cif")
    return vector(fingerprint(s))

class Descriptor:
    def __init__(self,lock):
        self.mu=np.asarray(lock["mean"])
        self.rotation=np.asarray(lock["axes"])
        self.bounds=np.asarray(lock["bounds"])

    def position(self,v):
        return (v-self.mu)@self.rotation.T

    def cell(self,y,grid=A["grid"]):
        u=(y-self.bounds[0])/(self.bounds[1]-self.bounds[0])
        return tuple(np.clip(np.floor(u*grid).astype(int),0,grid-1).tolist())

def run():
    f=P26/"reports/P26_dataset_A_manifest.csv"
    admitted={r["Group_ID"]:r["CIF_SHA256"] for r in rows(P27/"data_manifest/A_train.csv")}
    dataset=db()
    record=[r for r in dataset if r["Split"]=="train" and r["Group_ID"] in admitted]
    assert len(record)==len(admitted)==1847 and all(admitted[r["Group_ID"]]==r["CIF_SHA256"] for r in record)
    assert all(not ({r["Group_ID"] for r in dataset if r["Split"]==s}&admitted.keys()) for s in ("val","test"))
    if (DATA/"fit_train_features.npz").is_file():
        return audit(Descriptor(read(DATA/"behavior_pca.json")))
    with ProcessPoolExecutor(max_workers=A["fingerprint_workers"]) as q:
        x=np.stack(list(q.map(calc,record,chunksize=8)))
    centered=x-x.mean(0)
    _,values,v=np.linalg.svd(centered,full_matrices=False)
    projection=centered@v[:2].T
    design=dict(mean=x.mean(0).tolist(),axes=v[:2].tolist(),
                bounds=np.quantile(projection,A["range_quantiles"],axis=0).tolist(),
                variance_retention=float(np.sum(values[:2]**2)/np.sum(values**2)),
                trained=len(x),train_sha=digest(P27/"data_manifest/A_train.csv"),source_cif_bank_sha=digest(f),
                feature="P30 radial distribution plus .3 times log volume/atom; no composition")
    d=Descriptor(design)
    dump(DATA/"behavior_pca.json",design)
    np.savez_compressed(DATA/"fit_train_features.npz",x=x,xy=projection,
        group=np.asarray([r["Group_ID"] for r in record]))
    audit(d)

def audit(d):
    src=P31/"data/structural_features.csv"
    check_frozen(P31,src)
    ids=set(a for r in read(P31/"data/pool_manifest.json") if r["decoder"]=="C2" for a in r["candidate_ids"])
    ep={r["sample_id"]:r for r in read(P31/"data/p30_request_index.json") if r["sample_id"] in ids}
    records=[]
    for r in rows(src):
        if r["sample_id"] not in ids:
            continue
        ff=ast.literal_eval(r["rdf"])
        volume=float(r["primitive_volume_per_atom"])
        p=vector((np.array(ff),None,volume))
        records.append(dict(sample_id=r["sample_id"],x=p.tolist(),xy=d.position(p).tolist(),
              a=ast.literal_eval(r["independent"]), cell=d.cell(d.position(p)),
              unbounded=bool(np.any(d.position(p)<d.bounds[0]) or np.any(d.position(p)>d.bounds[1]))))
    assert len(records)==len(ids)
    z=np.asarray([r["x"] for r in records])
    pp=np.asarray([r["xy"] for r in records])
    independent=np.asarray([r["a"] for r in records])
    clos=[]
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    for j in rng("equivalence").choice(len(records),24,replace=False):
        r=records[j]
        x=ep[r["sample_id"]]
        original=Structure.from_dict(read(Path(x["evidence_dir"])/x["structure_json"]))
        copy=Structure.from_sites(list(reversed(list(original))))
        copy.translate_sites(range(len(copy)),[.13,.27,.19],frac_coords=True,to_unit_cell=True)
        assert matcher.fit(copy,original) and matcher.fit(original,copy)
        other=d.position(vector(fingerprint(copy)))
        f=d.cell(other)
        clos.append(dict(sample_id=r["sample_id"],same=f==tuple(r["cell"]),
              adjacent=max(abs(a-b) for a,b in zip(f,r["cell"]))<=1,
              shift=float(np.linalg.norm(other-r["xy"]))))
    radial=float(spearmanr(pdist(pp),pdist(z)).statistic)
    angle=float(spearmanr(pdist(pp),pdist(independent)).statistic)
    near=np.mean([r["adjacent"] for r in clos])
    criteria=dict(radial=radial>=A["radial_min_rho"],angular=angle>=A["angular_min_rho"],
                  equivalent=bool(near>=A["equivalence_same_or_adjacent"]))
    evidence=dict(passed=all(criteria.values()),gates=criteria,rows=len(records),
               rho_radial=radial,rho_independent=angle,equivalence=clos,
               outside=sum(r["unbounded"] for r in records),resolution={str(k):len({d.cell(r["xy"],k) for r in records}) for k in A["compare_grids"]})
    dump(DATA/"historical_descriptors.json",records)
    dump(DATA/"descriptor_gate.json",evidence)
    print("Descriptor",criteria,radial,angle,near,flush=True)
if __name__=="__main__":
    run()
