"""Three independent nearest-training views, frozen fingerprints and matched train IDs."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from data45 import BOS, EOS, STOI, csvrows
from event43 import read_events
from geometry38 import metric, profile
from study46 import DATA, HERE, PLAN, ROOT, data, dump, runpath, sha


POINT=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags="C_CONTIGUOUS")


def event_keys(ids):
    return tuple(sum((v+1) * (len(STOI)+1)**i for i,v in enumerate(e[4]))
                 for e in read_events([BOS,*ids,EOS]))


def encode(ids):
    return np.asarray(ids,dtype=np.int32)


class EditSearch:
    def __init__(self):
        self.lib=ct.CDLL(str(HERE/"runtime/edit46.so"))
        self.lib.edit_distance.argtypes=[POINT,ct.c_int,POINT,ct.c_int]
        self.lib.edit_distance.restype=ct.c_int
        self.lib.nearest_edit.argtypes=[POINT,ct.c_int,POINT,POINT,ct.c_int,ct.POINTER(ct.c_int)]
        self.lib.nearest_edit.restype=ct.c_int

    def catalog(self,seqs,keys):
        offsets=encode([0,*np.cumsum([len(s) for s in seqs]).tolist()])
        values=encode([v for s in seqs for v in s])
        return values,offsets,keys

    def nearest(self,query,catalog):
        value=ct.c_int()
        values,offsets,keys=catalog
        n=len(query)
        i=self.lib.nearest_edit(encode(query),n,values,offsets,len(keys),ct.byref(value))
        if i<0:
            raise ValueError("No editable nearest training sequence or query too long")
        return keys[i],value.value/max(n,int(offsets[i+1]-offsets[i])),value.value


def ground_truth(a,b):
    prev=list(range(len(b)+1))
    for ai,x in enumerate(a,1):
        now=[ai]
        for bi,y in enumerate(b,1):
            now.append(min(prev[bi]+1,now[-1]+1,prev[bi-1]+(x!=y)))
        prev=now
    return prev[-1]


def verify_edit(edit):
    rng=np.random.default_rng(46)
    checked=0
    for n in (0,1,2,10,31,32,63,64,65,81,127,128,129,191,192,193,255,256,300,384,415,512):
        for k in (0,1,17,63,64,65,201,361,415):
            a=rng.integers(15,size=n,dtype=np.int32)
            b=rng.integers(15,size=k,dtype=np.int32)
            assert edit.lib.edit_distance(a,len(a),b,len(b))==ground_truth(a,b),(n,k)
            checked+=1
        a=rng.integers(4,size=n,dtype=np.int32)
        assert edit.lib.edit_distance(a,len(a),a,len(a))==0
    for _ in range(16):
        q=rng.integers(4,size=int(rng.integers(1,180)),dtype=np.int32).tolist()
        c=[rng.integers(4,size=int(rng.integers(1,220)),dtype=np.int32).tolist() for _ in range(12)]
        xs=[ground_truth(q,x)/max(len(q),len(x)) for x in c]
        i,v,d=edit.nearest(q,edit.catalog(c,list(range(len(c)))))
        assert i==int(np.argmin(xs)) and abs(v-min(xs))<1e-12
    return checked+16


P26=ROOT/"experiments/P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv"
P38=ROOT/"experiments/P38_token_level_diversity_attribution/data/geometry_train.npz"
EDIT=TOKENS=EVENTS=GEO=GIDS=REFERENCE=None


def prepare(log_full=False):
    global EDIT,TOKENS,EVENTS,GEO,GIDS,REFERENCE
    if EDIT is not None:
        return
    EDIT=EditSearch()
    train=[r for r in csvrows(P26) if r["Split"]=="train"]
    ids=[r["Group_ID"] for r in train]
    sequences=[]
    token_ids=[]
    event_seq=[]
    event_ids=[]
    exclusions=[]
    freq=Counter(r["Composition"] for r in train)
    for r in train:
        ident=r["Group_ID"]
        try:
            raw=[STOI[w] for w in r["SLICES"].split()]
            if len(raw)>512:
                exclusions.append([ident,"token_length_above_512",len(raw)])
                continue
        except (ValueError,KeyError) as e:
            exclusions.append([ident,"token_reference_unavailable",repr(e)])
            continue
        sequences.append(raw)
        token_ids.append(ident)
        try:
            es=event_keys(raw)
        except ValueError as e:
            exclusions.append([ident,"P43_event_reference_unavailable",str(e)])
            continue
        event_seq.append(es)
        event_ids.append(ident)
    TOKENS=EDIT.catalog(sequences,token_ids)
    EVENTS=EDIT.catalog(event_seq,event_ids)
    with np.load(P38,allow_pickle=False) as file:
        indices=file["source_index"]
        assert np.array_equal(indices,np.arange(1903))
        GEO=list(zip(*(file[k] for k in ("rdf","element","volume","angle")),strict=True))
        assert len(GEO)==len(train)
        GIDS=ids
    # Check historical cached descriptor ordering against deterministic source landmarks.
    for i in (0,389,853,1123,1902):
        s=Structure.from_str(train[i]["CIF"],fmt="cif")
        assert all(np.allclose(a,b,rtol=1e-6,atol=1e-9) for a,b in zip(profile(s),GEO[i],strict=True)),i
    REFERENCE=freq
    if log_full:
        info=dict(train_total=len(train),fingerprints=len(GEO),token=len(sequences),event=len(event_seq),
              exclusions=exclusions,geometry_cache_sha=sha(P38),p26_manifest_sha=sha(P26),
              verified_edit_tests=verify_edit(EDIT))
        dump(DATA/"novelty_reference_audit.json",info)
        print("Novelty reference confirmed",len(train),len(sequences),len(event_seq),len(exclusions),flush=True)


@lru_cache(maxsize=20000)
def sequence_nearest(raw):
    tok=EDIT.nearest(raw,TOKENS)
    try:
        events=event_keys(raw)
    except ValueError as err:
        return tok,None,None,str(err)
    return tok,EDIT.nearest(events,EVENTS),len(events),None


def strata(value,geom,matched):
    if matched:
        return "TRAIN_MATCH"
    if geom is None:
        return "UNAVAILABLE"
    a,b=PLAN["fingerprint_cutoffs"]
    return "HIGH_SIMILARITY" if value<=a else "MID_SIMILARITY" if value<=b else "DISTANT"


def inspect_cell(entry):
    seed,a,dec=entry
    loc=runpath(seed,a)/dec
    rows=data(loc/"outcomes.json")
    coverage=[]
    stashes=[]
    for r in rows:
        if not r.get("structure_json"):
            continue
        raw=tuple(r["token_ids"][:r["first_eos"]])
        tok,event,count,event_error=sequence_nearest(raw)
        v=dict(candidate_id=r["candidate_id"],sample_id=r["sample_id"],eligible=r["eligible"],
               representative=r["unique"],new_unique=r["novel_unique"],train_match=r["training_match"],
               test_match=r["test_match"],matched_train_ids=r["reference_matches"].get("train",[]),
               composition=r["composition"],formula_train_frequency=REFERENCE[r["composition"]],
               target_system=r["target_system"],first_eos=r["first_eos"],length=len(raw),
               nodes=r["first_eos_nodes"],edge_count=None,generated_system=None,geometry_train=None,
               token_train={"id":tok[0],"normalized_distance":tok[1],"edits":tok[2]},
               event_train={"id":event[0],"normalized_distance":event[1],"edits":event[2]} if event else None,
               event_error=event_error)
        if count is not None:
            v["edge_count"]=sum(w>=((len(STOI)+1)**2) for w in event_keys(raw))
        p=Path(r["evidence_dir"])/r["structure_json"]
        s=Structure.from_dict(data(p))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",category=DeprecationWarning)
                v["generated_system"]=SpacegroupAnalyzer(s,symprec=.1,angle_tolerance=5.).get_crystal_system()
        except Exception as err:
            v["spacegroup_error"]=str(err)
        try:
            f=profile(s)
        except Exception as err:
            v["geometry_error"]=str(err)
        else:
            stashes.append((v,f))
        coverage.append(v)
    if stashes:
        distances,angular=metric([fp for _,fp in stashes],GEO)
        for i,(row,_) in enumerate(stashes):
            q=int(distances[i].argmin())
            angles=angular[i]
            row["geometry_train"]={"id":GIDS[q],"distance":float(distances[i,q]),
                "angle_distance":float(np.nanmin(angles)) if np.isfinite(angles).any() else None}
    for row in coverage:
        g=row["geometry_train"]
        row["similarity_bin"]=strata(g["distance"] if g else None,g,row["train_match"])
    dump(loc/"nearest_training.json",coverage)
    unique=[r for r in coverage if r["representative"]]
    def distribution(target,key):
        return dict(Counter(str(r[key]) for r in target))
    def median(target,f):
        v=[f(x) for x in target if f(x) is not None]
        return float(np.median(v)) if v else None
    def summarize(target):
        return dict(n=len(target),bins=distribution(target,"similarity_bin"),
                    train_matches=sum(r["train_match"] for r in target),formulas=distribution(target,"composition"),
                    target_system=distribution(target,"target_system"),predicted_system=distribution(target,"generated_system"),
                    node_counts=distribution(target,"nodes"),edge_counts=distribution(target,"edge_count"),
                    lengths=distribution(target,"length"),token_coverage=sum(r["token_train"] is not None for r in target),
                    event_coverage=sum(r["event_train"] is not None for r in target),
                    geometry_coverage=sum(r["geometry_train"] is not None for r in target),
                    nearest_token_median=median(target,lambda r:r["token_train"]["normalized_distance"] if r["token_train"] else None),
                    nearest_event_median=median(target,lambda r:r["event_train"]["normalized_distance"] if r["event_train"] else None),
                    nearest_geometry_median=median(target,lambda r:r["geometry_train"]["distance"] if r["geometry_train"] else None),
                    known_formula=sum(r["formula_train_frequency"]>0 for r in target),
                    formula_popularity_median=median(target,lambda r:r["formula_train_frequency"]))
    geometry_errors=sum("geometry_error" in r for r in coverage)
    print(seed,a,dec,"nearest",len(coverage),geometry_errors,flush=True)
    return dict(seed=seed,arm=a,decode=dec,all_reconstructed=summarize(coverage),unique=summarize(unique),
                status="PASS" if geometry_errors==0 else "PARTIAL")


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    prepare(log_full=True)
    if os.environ.get("P46_NOVELTY_PREFLIGHT")=="1":
        return
    tasks=[(s,a,d) for s in PLAN["seeds"] for a in (*PLAN["arms"],PLAN["auxiliary_arm"]) for d in ("C0","C2")]
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(inspect_cell,tasks,chunksize=1))
    dump(DATA/"novelty_statistics.json",results)


if __name__=="__main__":
    main()
