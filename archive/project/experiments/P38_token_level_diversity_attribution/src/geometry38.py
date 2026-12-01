"""Frozen P30 geometry and an independent local angular descriptor."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform

from core38 import A,ARMS,DATA,EXP,HERE,P26,ROOT,RUN,csv_out,dump,read,stream
from mbr28 import fingerprint


def angular(s):
    st=s.get_primitive_structure(tolerance=.25).get_reduced_structure()
    h=np.zeros(18)
    for center,neighbors in zip(st,st.get_all_neighbors(4),strict=True):
        # Include all ties at the eighth radial shell to preserve enumeration invariance.
        by_distance=sorted(neighbors,key=lambda n:n.nn_distance)
        cutoff=by_distance[min(7,len(by_distance)-1)].nn_distance+1e-7 if by_distance else 0
        vectors=np.asarray([n.coords-center.coords for n in by_distance if 1e-10<n.nn_distance<=cutoff])
        if len(vectors)>1:
            vectors=vectors/np.linalg.norm(vectors,axis=-1)[:,None]
            cos=(vectors@vectors.T)[np.triu_indices(len(vectors),1)]
            angles=np.arccos(np.clip(cos,-1,1))
            h+=np.histogram(angles,bins=np.linspace(0,np.pi,19))[0]
    return h/max(np.linalg.norm(h),1e-10)


def profile(s):
    return [*fingerprint(s),angular(s)]


def values(profiles):
    return tuple(map(np.asarray,zip(*profiles,strict=True)))


def metric(left,right=None):
    rdf,el,v,ang=values(left)
    rd,er,v2,ag=values(right) if right is not None else (rdf,el,v,ang)
    volume=np.exp(-np.abs(np.log(v[:,None])-np.log(v2[None,:])))
    d=1-np.clip(.75*(rdf@rd.T)+.15*(el@er.T)+.10*volume,0,1)
    a=1-np.clip(ang@ag.T,0,1)
    no_angle=(np.linalg.norm(ang,axis=1)==0)[:,None]|(np.linalg.norm(ag,axis=1)==0)[None,:]
    a[no_angle]=np.nan
    return d,a


def match(matcher,a,b):
    return a.composition.reduced_formula==b.composition.reduced_formula and matcher.fit(a,b) and matcher.fit(b,a)


def from_file(record):
    return Structure.from_dict(read(Path(record["evidence_dir"])/record["structure_json"]))


def train_profile(row):
    try:
        s=Structure.from_str(row["CIF"],fmt="cif")
        return row["Structure_ID"] if "Structure_ID" in row else row.get("ID",""),profile(s),None
    except Exception as e:
        return "",None,dict(error=type(e).__name__,message=str(e))


def main():
    hist=read(EXP/"P30_constrained_curriculum/data/A_statistics.json")
    catalog={r["sample_id"]:r for r in stream(DATA/"request_manifest.jsonl.gz")}
    train_path=P26/"reports/P26_dataset_A_manifest.csv"
    with train_path.open(newline="") as f:
        train=[r for r in csv.DictReader(f) if r["Split"]=="train"]
    cache=DATA/"geometry_train.npz"
    if cache.exists():
        with np.load(cache,allow_pickle=False) as rec:
            train_fp=list(zip(*(rec[k] for k in ("rdf","element","volume","angle")),strict=True))
    else:
        with ProcessPoolExecutor(max_workers=8) as pool:
            jobs=list(pool.map(train_profile,train,chunksize=4))
        errors=[e for _,_,e in jobs if e]
        if errors:
            dump(DATA/"train_geometry_errors.json",errors)
        train_fp=[s for _,s,e in jobs if e is None]
        arrays=values(train_fp)
        np.savez(cache,rdf=arrays[0],element=arrays[1],volume=arrays[2],angle=arrays[3],
                 source_index=[i for i,k in enumerate(jobs) if k[2] is None])
    assert train_fp
    original={}
    types={}
    for arm in ARMS:
        for r in read(A/"runs"/arm/"outcomes.json"):
            if r["full_reconstruction"]:
                original[r["sample_id"]]=r
    structure_records=[]
    analysis={}
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    for arm in ("C0","C2"):
        ref=hist["metrics"][arm]
        unique=list(ref["unique_ids"])
        novel=set(ref["novel_ids"])
        generated=[r for r in original if original[r]["arm"]==arm]
        structs={sid:from_file(original[sid]) for sid in generated}
        geom={sid:profile(obj) for sid,obj in structs.items()}
        d,a=metric([geom[sid] for sid in unique])
        np.fill_diagonal(d,0)
        tri=np.triu_indices(len(unique),1)
        combined=float(d[tri].mean())
        assert abs(combined-ref["structural_distance"])<1e-10
        labels=fcluster(linkage(squareform(d,checks=False),method="complete"),t=.20,criterion="distance")
        row_ii={sid:i for i,sid in enumerate(unique)}
        cell={sid:[j for j,other in enumerate(unique) if j!=i and
            (catalog[sid]["task"],catalog[sid]["train_seed"])==(catalog[other]["task"],catalog[other]["train_seed"])]
            for i,sid in enumerate(unique)}
        dt,at=metric([geom[sid] for sid in generated],train_fp)
        sub={}
        for j,sid in enumerate(generated):
            r=original[sid]
            i=row_ii.get(sid)
            options=[sid] if i is not None else [x for x in unique if match(matcher,structs[sid],structs[x])]
            peers=cell.get(sid,[])
            structure_records.append(dict(sample_id=sid,arm=arm,reasonable=r["reasonable"],
                 representative=options[0] if options else None,unique=i is not None,novel=i is not None and sid in novel,
                 composition=r.get("composition"),nodes=len(structs[sid]),angle_valid=bool(np.linalg.norm(geom[sid][3])),
                 cluster=int(labels[row_ii[options[0]]]) if options else None,
                 nearest_same_pool=float(d[i,peers].min()) if peers else None,
                 mean_same_pool=float(d[i,peers].mean()) if peers else None,
                 mean_angle_same_pool=float(np.nanmean(a[i,peers])) if peers and np.isfinite(a[i,peers]).any() else None,
                 nearest_train=float(dt[j].min()),nearest_train_index=int(np.argmin(dt[j])),
                 nearest_train_angle=float(np.nanmin(at[j])) if np.isfinite(at[j]).any() else None))
        for task in ("eform","bandgap","joint"):
            for seed in (42,43,44):
                u=[i for i,sid in enumerate(unique) if (catalog[sid]["task"],catalog[sid]["train_seed"])==(task,seed)]
                x=d[np.ix_(u,u)]
                y=a[np.ix_(u,u)]
                mask=np.triu_indices(len(u),1)
                sub[f"{task}:{seed}"]=dict(unique=len(u),geometry=float(x[mask].mean()) if len(u)>1 else None,
                      angle=float(np.nanmean(y[mask])) if len(u)>1 and np.isfinite(y[mask]).any() else None)
        ma=float(np.nanmean(a[tri]))
        gen_fp=values([geom[x] for x in generated])
        out=DATA/f"historical_fingerprints_{arm}.npz"
        np.savez(out,sample_id=np.array(generated),rdf=gen_fp[0],element=gen_fp[1],volume=gen_fp[2],angle=gen_fp[3])
        np.savez(DATA/f"unique_geometry_{arm}.npz",sample_id=unique,distance=d,angle=a,clusters=labels)
        analysis[arm]=dict(unique=len(unique),all_reconstructed=len(generated),frozen_geom=combined,angle=ma,
            clusters=int(len(set(labels))),cluster_cutoff=.20,train_profiles=len(train_fp),train_attempted=len(train),by_checkpoint=sub)
        print("CPU geometry",arm,analysis[arm],flush=True)
    csv_out(DATA/"historical_structure_geometry.csv",structure_records)
    dump(DATA/"historical_geometry_summary.json",analysis)


if __name__=="__main__":
    main()
