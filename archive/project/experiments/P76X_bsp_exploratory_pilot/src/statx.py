"""Frozen structure matching, joint-yield, and paired request-group analysis."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
from pymatgen.core import Structure
from sklearn.linear_model import Ridge

from benchmark import features, read as p76read
from geometry38 import metric, profile
from reference65 import matcher, pair, raw_references
from resample65 import catalogue

OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[1]
DESIGN=json.loads((OUT/"configs/design.json").read_text())
CASES=("A0","A0-T","A1","A2","A3","A4","A1eq","A2eq","A3eq","A4eq")
BANK=defaultdict(list)
TRAIN=ROOT/"experiments/P65_evaluation_reliability_audit/p0_validation/local_training_and_calibration_manifest.csv"
RIDGE=None
FEATURES=None


def read(path):
    return json.loads(path.read_text())


def dump(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def finite(value):
    return float(value) if value is not None and math.isfinite(float(value)) else None


def held(x,threshold=.35):
    return x is not None and abs(x)<=threshold


def arm_rows(arm,total):
    src=OUT/"reconstruction/results"/arm
    scores=OUT/"evaluators/alignn"/arm
    rows=[]
    references={}
    prior=defaultdict(list)
    pair_unknown=0
    m=matcher()
    fps=[]
    reps=set()
    for i in range(total):
        r=read(src/f"{i:04}.json")
        a=read(scores/f"{i:04}.json")
        assert a["sample_id"]==r["sample_id"] and r["candidate_id"]==i
        row=dict(id=r["sample_id"],request=r["request_id"],batch=r["batch_id"],status=r["status"],
                 target=r["condition"]["formation_energy_per_atom"],reasonable=r["reasonable"],
                 full=r.get("full_reconstruction",False),syntax=r.get("syntax_valid",False),parse=r.get("parse_ok",False),
                 formula=None,natoms=None,elements=None,ALIGNN=finite(a["prediction"]),P0=finite(r.get("eform_proxy")),
                 score_error=a["error"],evidence=r.get("evidence_dir"),cpu_s=r.get("worker_cpu_s") or 0,
                 assoc=[],ref={"supervised":None,"union":None},ref_unknown=[],ridge=None,hit=False)
        rows.append(row)
        if not row["reasonable"]:
            continue
        st=Structure.from_dict(read(Path(r["evidence_dir"])/r["structure_json"]))
        row["formula"]=formula=st.composition.reduced_formula
        row["elements"]=sorted(st.composition.get_el_amt_dict())
        row["natoms"]=len(st)
        row["ridge"]=float(RIDGE.predict(features(st.composition)[None,FEATURES])[0])
        row["p0_error"]=None if row["P0"] is not None else "FROZEN_PROXY_MISSING"
        txt_match=[]
        if formula not in references:
            references[formula]=[(t,Structure.from_str(t["cif"],fmt="cif")) for t in BANK.get(formula,())]
        unresolved=set()
        for t,v in references[formula]:
            kinds=["union","supervised"] if t["collection"]=="supervised" else ["union"]
            if all(row["ref"][k] for k in kinds):
                continue
            try:
                yes,one=pair(m,st,v)
            except Exception as err:
                pair_unknown+=1
                unresolved.update(kinds)
                row.setdefault("matcher_errors",[]).append((t["group"],repr(err)))
                continue
            if one:
                unresolved.update(kinds)
                row.setdefault("one_way_reference",[]).append(t["group"])
            if yes:
                for k in kinds:
                    row["ref"][k]=t["group"]
                txt_match.append(t["group"])
        row["ref_unknown"]=sorted(k for k in unresolved if not row["ref"][k])
        row["reference_witnesses"]=txt_match
        for j,q in prior[formula]:
            try:
                same,one=pair(m,st,q)
            except Exception as err:
                pair_unknown+=1
                row.setdefault("matcher_errors",[]).append((j,repr(err)))
                continue
            if same:
                row["assoc"].append(j)
            if one:
                row.setdefault("one_way_previous",[]).append(j)
        prior[formula].append((i,st))
        if not any(j in reps for j in row["assoc"]):
            reps.add(i)
            try:
                fps.append(profile(st))
            except (ValueError,RuntimeError) as err:
                row["geometry_error"]=repr(err)
    geometry=None
    angular=None
    if len(fps)>1:
        d,a=metric(fps)
        ix=np.triu_indices(len(d),k=1)
        geometry=float(d[ix].mean())
        angles=a[ix]
        if np.isfinite(angles).any():
            angular=float(np.nanmean(angles))
    dump(OUT/"statistics"/f"geometry_{arm}.json",dict(rdf_composite_mean=geometry,angular_mean=angular,
        supported=len(fps),all_unique=len(reps),matcher_unresolved=pair_unknown))
    dump(OUT/"statistics"/f"rows_{arm}.json",rows)
    print("MATCH",arm,len(rows),sum(r["reasonable"] for r in rows),flush=True)
    return arm


def match_once(arm,total):
    with (OUT/"runtime"/f"matching_{arm}.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if (OUT/"statistics"/f"rows_{arm}.json").exists():
            assert len(read(OUT/"statistics"/f"rows_{arm}.json"))==total
            assert (OUT/"statistics"/f"geometry_{arm}.json").exists()
            return arm
        return arm_rows(arm,total)


def subset(rows,target=None):
    if target is None:
        return [dict(r) for r in rows]
    pick=[i for i,r in enumerate(rows) if r["target"]==target]
    lookup={old:new for new,old in enumerate(pick)}
    return [dict(rows[i],assoc=[lookup[x] for x in rows[i]["assoc"] if x in lookup]) for i in pick]


def grouped_boot(rows,seed):
    groups=sorted({r["batch"] for r in rows})
    bins=defaultdict(list)
    index={u:k for k,u in enumerate(groups)}
    typ={q["batch"]:q["target"] for q in rows}
    for u in groups:
        bins[typ[u]].append(index[u])
    rng=np.random.default_rng(seed)
    w=np.zeros((DESIGN["bootstrap_reps"],len(groups)),int)
    for group in bins.values():
        w[:,group]=rng.multinomial(len(group),[1/len(group)]*len(group),size=len(w))
    return w,np.array([index[x["batch"]] for x in rows])


def get_tape(rows,method,cfg,west,scope,weights,lookup,bootstrap=True):
    quality=[]
    for r in rows:
        pred=r[method] if r["reasonable"] else None
        diff=None if pred is None else pred-r["target"]
        hit=held(diff,cfg) if west is None else diff is not None and cfg-west>=abs(diff)
        quality.append(dict(r,hit=hit))
    obs=catalogue(quality,np.ones((1,weights.shape[1]),int),lookup,len(rows),scope)
    boot=catalogue(quality,weights,lookup,len(rows),scope) if bootstrap else None
    return {k:float(x[0]) for k,x in obs.items()},boot


def compare(points,boots):
    primary,base=points
    p=primary-base
    b,c=boots
    delta=b-c
    recenter=delta-delta.mean()+p
    return dict(delta_pp=p,relative_pct=(p/abs(base)*100 if base else None),
        raw95=np.quantile(delta,[.025,.975]).tolist(),
        centered95=np.quantile(recenter,[.025,.975]).tolist(),bootstrap_delta=recenter.tolist())


def conditional_response(rows,method):
    groups=defaultdict(list)
    for r in rows:
        if r["reasonable"] and r[method] is not None:
            groups[r["target"]].append(r[method])
    means={k:float(np.mean(a)) for k,a in sorted(groups.items())}
    vals=[(r["target"],r[method]) for r in rows if r["reasonable"] and r[method] is not None]
    x,y=np.asarray(vals,dtype=float).T if vals else ([],[])
    coeff=float(np.polyfit(x,y,1)[0]) if len(means)>1 else None
    corr=float(np.corrcoef(x,y)[0,1]) if len(means)>1 and np.ptp(y)>0 else None
    return dict(means=means,slope=coeff,pearson=corr,n={k:len(v) for k,v in groups.items()})


def main():
    global RIDGE,FEATURES
    p=ArgumentParser()
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--no-rematch",action="store_true")
    mode.add_argument("--match-ready",action="store_true",
                      help="Reuse the frozen matching protocol as each arm's evidence is complete.")
    args=p.parse_args()
    warnings.filterwarnings("ignore",module="pymatgen")
    lock=read(OUT/"configs/execution_lock.json")
    total=lock["requests_per_case"]
    n=DESIGN["bootstrap_reps"]
    if not args.no_rematch:
        for val in raw_references().values():
            BANK[val["formula"]].append(val)
        rr=[r for r in p76read(TRAIN) if r["source"]=="project_train"]
        X=np.stack([features(r["formula"]) for r in rr])
        FEATURES=X.any(0)
        RIDGE=Ridge(alpha=1).fit(X[:,FEATURES],[float(r["target"]) for r in rr])
        with ProcessPoolExecutor(max_workers=6) as pool:
            tasks={}
            todo={key for key in CASES if not (OUT/"statistics"/f"rows_{key}.json").exists()}
            deadline=time.monotonic()+7200
            while todo:
                for key in CASES:
                    if key not in todo:
                        continue
                    if args.match_ready and any(
                        len(list((OUT/folder/key).glob("*.json")))!=total
                        for folder in ("reconstruction/results","evaluators/alignn")
                    ):
                        continue
                    tasks[key]=pool.submit(match_once,key,total)
                    todo.remove(key)
                for task in tasks.values():
                    if task.done():
                        task.result()
                if todo:
                    if time.monotonic()>deadline:
                        raise TimeoutError("Missing complete reconstruction and ALIGNN records")
                    time.sleep(5)
            for task in tasks.values():
                task.result()
        if args.match_ready:
            return
    loads={key:read(OUT/"statistics"/f"rows_{key}.json") for key in CASES}
    endpoints={}
    draws={}
    strata={}
    for name,target in (("primary",-1.),("all",None),("low",-1.35),("high",-.65)):
        endpoints[name]={}
        draws[name]={}
        sub={k:subset(rows,target) for k,rows in loads.items()}
        ref=sub["A0"]
        for v in sub.values():
            assert [r["request"] for r in v]==[r["request"] for r in ref]
        weights,lookup=grouped_boot(ref,DESIGN["bootstrap_seed"])
        for key,rows in sub.items():
            summary={}
            store={}
            for met in ("ALIGNN","P0","ridge"):
                y=[abs(r[met]-r["target"]) for r in rows if r["reasonable"] and r[met] is not None]
                summary[met]=dict(coverage_count=len(y),mae=float(np.mean(y)) if y else None)
                for scope in ("supervised","union"):
                    obs,boot=get_tape(rows,met,.35,None,scope,weights,lookup,
                                      bootstrap=name=="primary" and scope=="supervised")
                    summary[met][scope]=obs
                    if boot is not None:
                        store[met,scope]=boot
                if met!="ridge":
                    obs,_=get_tape(rows,met,.35,.05,"supervised",weights,lookup,bootstrap=False)
                    summary[met]["inside_by_0p05_joint_pp"]=obs["joint"]
            endpoints[name][key]=dict(n=len(rows),metrics=summary,
                full=sum(r["full"] for r in rows),reasonable=sum(r["reasonable"] for r in rows),
                cpu_s=sum(r["cpu_s"] for r in rows),statuses=Counter(r["status"] for r in rows),
                element_counts=Counter(e for r in rows if r["reasonable"] for e in r["elements"]),
                formula_counts=Counter(r["formula"] for r in rows if r["reasonable"]),
                atom_count=float(np.mean([r["natoms"] for r in rows if r["reasonable"]])) if any(r["reasonable"] for r in rows) else None)
            draws[name][key]=store
        strata[name]=dict(weight_shape=list(weights.shape),sample_requests=len(ref))
    compares={}
    for design,a,controls in (("same_exposure","A3",["A0","A0-T","A1","A2","A4"]),("equal_compute","A3eq",["A0","A0-T","A1eq","A2eq","A4eq"])):
        comparison={}
        for x in controls:
            for met in ("ALIGNN","P0","ridge"):
                for q in ("unique","novel","joint","reasonable"):
                    k1=(met,"supervised")
                    pts=[endpoints["primary"][arm]["metrics"][met]["supervised"][q] for arm in (a,x)]
                    bs=[draws["primary"][arm][k1][q] for arm in (a,x)]
                    comparison[f"{a}_vs_{x}:{met}:{q}"]=compare(pts,bs)
        compares[design]=comparison
    response={key:{m:conditional_response(rows,m) for m in ("ALIGNN","P0","ridge")} for key,rows in loads.items()}
    dump(OUT/"statistics/responses.json",response)
    dump(OUT/"statistics/metrics.json",dict(endpoints=endpoints,bootstrap_strata=strata))
    dump(OUT/"statistics/comparisons_and_draws.json",compares)
    print("STATISTICS DONE",flush=True)


if __name__=="__main__":
    main()
