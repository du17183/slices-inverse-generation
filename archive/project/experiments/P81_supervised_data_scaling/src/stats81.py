"""Historical and common library matching with fixed proxy and request-bootstrap rules."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import analyze77
import match79
import stats79
from pymatgen.core import Composition,Structure
from sklearn.linear_model import Ridge

from common81 import BOOT,BOOT_SEED,MP,OUT,P65,arms,data,dump,fields,read,sizes,textsha,sha
from panel81 import PHASES,manifest,roster

PHASE_ROOT=None
CASES={}
PANEL={}
EXTRA=defaultdict(list)
COEFF=None
FEATURES=None
TRAIN_IDS={}
SCOPES=("supervised","union","common")


def library():
    stats79.init()
    old={r["group"] for items in match79.BANK.values() for r in items}
    assert len(old)==23583
    new_source=fields(MP/"train.csv")
    train_max=data(sizes()[-1])[0]
    train_ids={q["group"] for q in train_max}
    conf={q["structure_identity"]:q for q in fields(OUT/"manifests/P81_supervised_data_manifest.csv")}
    history=old
    added=[]
    for group in sorted(train_ids):
        r=conf[group]
        if r["anchor"]=="True":
            assert group in history
            continue
        src=new_source[int(r["original_cif_row_0based"])]
        assert src["material_id"]==r["material_id"] and textsha(src["cif"])==r["original_cif_sha256"]
        record=dict(group=group,label="train",energy=float(r["formation_energy_per_atom"]),cif=src["cif"],slices=r["slices"])
        formula=Composition(r["composition"]).reduced_formula
        analyze77.LOCAL[formula].append(record)
        if group not in history:
            EXTRA[formula].append(record)
            added.append(dict(group=group,cif_sha256=r["original_cif_sha256"],source_material=r["material_id"],composition=formula))
    for n in sizes():
        TRAIN_IDS[n]=set(q["group"] for q in data(n)[0])
    dest=OUT/"manifests/common_reference.json"
    reference=dict(historical_nominal_supervised=1903,historical_nominal_union=23583,
             unified_nominal_count=len(history|train_ids),added=added,
             old_reference_sha256=sha(P65/"reference_library/reference_manifest.csv"),
             active_pool=max(sizes()))
    if dest.exists():
        assert read(dest)==reference
    else:
        dump(dest,reference)
    learn=[r for r in match79.p76read(match79.TRAIN) if r["source"]=="project_train"]
    x=np.stack([match79.features(r["formula"]) for r in learn])
    global COEFF,FEATURES
    FEATURES=x.any(0)
    COEFF=Ridge(alpha=1).fit(x[:,FEATURES],[float(r["target"]) for r in learn])
    path=OUT/"manifests/composition_ridge_identity.json"
    diagnostic=dict(corpus_sha256=sha(match79.TRAIN),train_n=len(learn),alpha=1.,coefficients=COEFF.coef_.tolist(),
                    intercept=float(COEFF.intercept_),feature_mask=FEATURES.tolist())
    if path.exists():
        assert read(path)==diagnostic
    else:
        dump(path,diagnostic)


def discover_common(r,endpoint,matcher):
    r["ref"]["common"]=r["ref"]["union"]
    if "union" in r["ref_unknown"]:
        r["ref_unknown"].append("common")
    if not r["reasonable"] or r["ref"]["common"] or not EXTRA[r["formula"]]:
        return
    st=Structure.from_dict(read(Path(endpoint["evidence_dir"])/endpoint["structure_json"]))
    for q in EXTRA[r["formula"]]:
        try:
            found,asym=analyze77.pair(matcher,st,analyze77.reference(q["cif"]))
            if found:
                r["ref"]["common"]=q["group"]
                if "common" in r["ref_unknown"]:
                    r["ref_unknown"].remove("common")
                return
            if asym and "common" not in r["ref_unknown"]:
                r["ref_unknown"].append("common")
        except (ValueError,RuntimeError,TypeError,ArithmeticError,IndexError) as err:
            if "common" not in r["ref_unknown"]:
                r["ref_unknown"].append("common")
            r.setdefault("common_matching_errors",[]).append((q["group"],repr(err)))


def match(case):
    t=time.monotonic()
    conf=CASES[case]
    n=conf["n"]
    group_counts={g:0 for g in TRAIN_IDS[max(sizes())]}
    if n:
        q,tape,_=data(n)
        count=np.bincount(tape[:conf["step"]].flatten(),minlength=n)
        group_counts.update({v["group"]:int(c) for v,c in zip(q,count,strict=True)})
    analyze77.FREQUENCY[conf["step"]]=group_counts
    analyze77.augmented(case)
    output=PHASE_ROOT/"analysis"/f"rows_{case}.json"
    rows=read(output)
    matcher=analyze77.matcher()
    rec=PHASE_ROOT/"reconstruction/results"/case
    for i,r in enumerate(rows):
        discover_common(r,read(rec/f"{i:04d}.json"),matcher)
        if r["reasonable"]:
            r["Ridge"]=float(COEFF.predict(match79.features(r["formula"])[None,FEATURES])[0])
        else:
            r["Ridge"]=None
    dump(output,rows)
    dump(PHASE_ROOT/"analysis"/f"work_{case}.json",dict(match_s=time.monotonic()-t))


def response(rows):
    by=defaultdict(list)
    for r in rows:
        by[r["target"]].append(r)
    out={}
    for key,subset in sorted(by.items()):
        n=len(subset)
        vals=[r for r in subset if r["reasonable"]]
        p=dict(n=n,reasonable=100*len(vals)/n,composition_unique=len({r["formula"] for r in vals}),
               composition_most_common=Counter(r["formula"] for r in vals).most_common(12),
               oxygenated_fraction=sum("O" in r["elements"] for r in vals)/len(vals) if vals else None)
        for m in ("ALIGNN","P0","Ridge"):
            pred=[r[m] for r in vals if r[m] is not None]
            p[m]=dict(count=len(pred),mean=float(np.mean(pred)) if pred else None,
                      mae=float(np.mean([abs(a-key) for a in pred])) if pred else None,
                      hits=int(sum(abs(v-key)<=.35 for v in pred)),
                      valid_hit_frac=sum(abs(v-key)<=.35 for v in pred)/len(pred) if pred else None)
        out[key]=p
    slopes={}
    if len(out)==2:
        l,r=sorted(out)
        for p in ("ALIGNN","P0","Ridge"):
            a,b=out[l][p]["mean"],out[r][p]["mean"]
            slopes[p]=(b-a)/(r-l) if a is not None and b is not None else None
    return dict(window_summary=out,slope=slopes)


def run(phase):
    global PHASE_ROOT,CASES
    r=OUT/phase
    PHASE_ROOT=r
    CASES=manifest(phase)
    rs=roster(phase)
    stats79.ROOT=r
    stats79.N=len(rs)
    stats79.ROSTER=rs
    analyze77.OUT=r
    analyze77.statx=match79
    analyze77.link_rows=stats79.local_link
    match79.OUT=r
    match79.DESIGN=dict(bootstrap_reps=BOOT,bootstrap_seed=BOOT_SEED)
    waiting=[c for c in CASES if not (r/"analysis"/f"work_{c}.json").exists()]
    t=time.monotonic()
    if waiting:
        library()
        with ProcessPoolExecutor(max_workers=14) as executor:
            list(executor.map(match,waiting))
    common={}
    storage={}
    for c,info in CASES.items():
        q=read(r/"analysis"/f"rows_{c}.json")
        assert [x["request"] for x in q]==[x["request_id"] for x in rs]
        n=len(rs)
        w,idx=match79.grouped_boot(q,BOOT_SEED)
        metric={}
        historical={}
        for kind in ("ALIGNN","P0"):
            val=[abs(x[kind]-x["target"]) for x in q if x["reasonable"] and x[kind] is not None]
            for scope in SCOPES:
                v,z=match79.get_tape(q,kind,.35,None,scope,w,idx,bootstrap=scope=="common")
                if scope=="common":
                    metric[kind]=dict(**v,coverage=100*len(val)/n,mae=float(np.mean(val)) if val else None,
                                 valid_hit_pct=100*sum(d<=.35 for d in val)/len(val) if val else None)
                    storage.update({f"{c}/{kind}/{k}":a for k,a in z.items()})
                else:
                    historical.setdefault(kind,{})[scope]=v
        pipe=read(r/"generation"/c/"done.json")
        common[c]=dict(n=n,arm=info["arm"],step=info["step"],metrics=metric,historical=historical,
                    own_train_match=100*sum(any(z["training_draws_through_step"]>0 for z in x["train_matches"]) for x in q)/n,
                    duplicate_pp=metric["ALIGNN"]["reasonable"]-metric["ALIGNN"]["unique"],
                    common_reference_unknown=sum("common" in x["ref_unknown"] for x in q),
                    graph=read(r/"analysis"/f"graph_{c}.json"),
                    response=response(q),status_counts=Counter(x["status"] for x in q),
                    decode_s=sum(v["held_segment_s"] for v in pipe["times"]),cpu_worker_s=sum(x["cpu_s"] for x in q))
    p=r/"analysis/boot_tapes.partial"
    with p.open("wb") as f:
        np.savez_compressed(f,**storage)
    p.replace(p.with_suffix(".npz"))
    dump(r/"analysis/metrics.json",common)
    dump(r/"analysis/cpu_receipt.json",dict(cases=len(CASES),n_per_case=len(rs),statistics_wall_s=time.monotonic()-t))
    print("METRICS",phase,len(rs),len(CASES),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=PHASES)
    run(p.parse_args().phase)
