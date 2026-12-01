"""Rejoin frozen request, generation, CIF, proxy, and matching receipts."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
import os
from pathlib import Path
from threading import Lock

import numpy as np
from pymatgen.io.cif import CifFile

HOME=Path(__file__).resolve().parents[1]
EXP=HOME.parent
SOURCES={92:EXP/"P92_structured_transformer_architecture",93:EXP/"P93_pra_k2_synergy_validation"}
P76=EXP/"P76R_bsp_evaluation_and_training"
SEEDS=(9301,9302,9303)
ARMS=("MLE","K2","PRA","PRA-K2")
LABEL=dict(zip(ARMS,("MLE","K2","PRA-MLE","PRA-K2")))
PROXIES=("ALIGNN","P0")
FROZEN={}
SEEN={}
MUTEX=Lock()


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def index():
    if FROZEN:
        return
    for s,folder in SOURCES.items():
        FROZEN[s]={n:h for h,n in (x.split("  ",1) for x in (folder/"SHA256SUMS").read_text().splitlines())}


def tracked(path,raw=True):
    path=Path(path).resolve()
    with path.open("rb") as f:
        if raw:
            data=f.read()
            h=sha256(data).hexdigest()
        else:
            data=None
            obj=sha256()
            for chunk in iter(lambda:f.read(1<<22),b""):
                obj.update(chunk)
            h=obj.hexdigest()
    fixture=None
    for s,base in SOURCES.items():
        if path.is_relative_to(base):
            fixture=FROZEN[s].get(str(path.relative_to(base)))
            if path.name!="SHA256SUMS":
                assert fixture==h,(path,fixture,h)
            break
    with MUTEX:
        old=SEEN.setdefault(str(path),(h,fixture))
        assert old==(h,fixture),path
    return data


def read(path):
    return json.loads(tracked(path))


def dump(path,obj):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def write_csv(path,rows):
    rows=list(rows)
    assert rows,path
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(".partial")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False,separators=(",",":")) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    tmp.replace(path)


def criteria(r,proxy):
    return r["reasonable"] and r[proxy] is not None and abs(r[proxy]-r["target"])<=0.35


def catalogue(rows):
    reps={}
    for i,r in enumerate(rows):
        if not r["reasonable"]:
            continue
        assert all(0<=j<i and rows[j]["reasonable"] for j in r["assoc"])
        assert len(set(r["assoc"]))==len(r["assoc"])
        first=min((j for j in r["assoc"] if j in reps),default=i)
        if first==i:
            reps[i]=[]
        reps[first].append(i)
        r["rep"]=first
    for rep,members in reps.items():
        r=rows[rep]
        assert r["reasonable"]
        r["unique"]=True
        r["novel"]=not r["ref"]["common"] and "common" not in r["ref_unknown"]
        for p in PROXIES:
            q=[rows[i] for i in members]
            r[f"{p}_class_has_prediction"]=any(t[p] is not None for t in q)
            r[f"{p}_class_hit"]=any(criteria(t,p) for t in q)
            r[f"{p}_joint"]=r[f"{p}_class_hit"] and r["novel"]
    return reps


def expected_metrics(rows,p):
    v=[abs(r[p]-r["target"]) for r in rows if r["reasonable"] and r[p] is not None]
    pct=lambda key:100*sum(bool(r.get(key)) for r in rows)/len(rows)
    return dict(reasonable=pct("reasonable"),unique=pct("unique"),novel=pct("novel"),joint=pct(p+"_joint"),
                hits=100*sum(criteria(r,p) for r in rows)/len(rows),coverage=100*len(v)/len(rows),
                mae=float(np.mean(v)) if v else None,
                valid_hit_pct=100*sum(d<=.35 for d in v)/len(v) if v else None)


def cif_identity(cif_json,cif_bytes,receipt):
    block=next(iter(CifFile.from_str(cif_bytes.decode()).data.values())).data
    coords=np.array([block[f"_atom_site_fract_{k}"] for k in "xyz"],dtype=float).T
    jsoncoords=np.array([s["abc"] for s in cif_json["sites"]])
    jsonsym=[s["species"][0]["element"] for s in cif_json["sites"]]
    sym=block["_atom_site_type_symbol"]
    assert all(len(s["species"])==1 and s["species"][0]["occu"]==1 for s in cif_json["sites"])
    assert all(float(x)==1 for x in block["_atom_site_occupancy"])
    assert list(sym)==jsonsym and np.allclose(coords,jsoncoords,atol=6e-8,rtol=0)
    l=cif_json["lattice"]
    vals={**{"_cell_length_"+k:l[k] for k in "abc"},**{"_cell_angle_"+k:l[k] for k in ("alpha","beta","gamma")}}
    assert all(np.isclose(float(block[k]),v,atol=6e-8,rtol=0) for k,v in vals.items())
    assert isclose(l["volume"]/len(jsonsym),receipt["volume_per_atom_A3"],rel_tol=2e-8)
    assert sorted(set(jsonsym))==receipt["elements"]
    return len(jsonsym)


def audit_cell(job):
    edition,seed,case,config,roster,original,summary=job
    base=SOURCES[edition]/"runs"/str(seed)/"test"
    records=[]
    for f in sorted((base/"generation"/case).glob("block_*.json")):
        batch=read(f)
        assert batch["weight_sha"]==config["sha256"]
        records.extend(batch["records"])
    n=len(roster)
    recdir=base/"reconstruction/results"/case
    scoredir=base/"evaluators/alignn"/case
    assert len(records)==n==len(list(recdir.glob("*.json")))==len(list(scoredir.glob("*.json")))
    assert len({r["sample_id"] for r in records})==n==len({r["request_id"] for r in records})
    timings=read(base/"generation"/case/"done.json")
    assert timings["count"]==n and timings["weight_sha"]==config["sha256"]
    rows=read(base/"analysis"/f"rows_{case}.json")
    assert len(rows)==n
    output=[]
    for i,(g,req,a) in enumerate(zip(records,roster,rows,strict=True)):
        rp,ap=(d/f"{i:04d}.json" for d in (recdir,scoredir))
        r,p=read(rp),read(ap)
        assert req["candidate_id"]==r["candidate_id"]==g["candidate_id"]==i
        assert req["request_id"]==r["request_id"]==g["request_id"]==a["request"]
        assert g["sample_id"]==r["sample_id"]==p["sample_id"]==a["id"]
        assert all(g[k]==r[k] for k in ("token_ids","slices","first_eos","condition","target_system","weight_sha"))
        assert g["condition"]==req["condition"] and g["target_system"]==req["target_system"] and g["rng_seed"]==req["rng"]
        assert g["train_seed"]==config["training_seed"] and g["cohort_seed"]==seed and g["weight_sha"]==config["sha256"]
        assert a["target"]==req["condition"]["formation_energy_per_atom"]
        assert a["status"]==r["status"] and a["full"]==r["full_reconstruction"] and a["reasonable"]==r["reasonable"]
        assert a["parse"]==r["parse_ok"] and a["syntax"]==r["syntax_valid"]
        assert a["ALIGNN"]==p["prediction"] and a["score_error"]==p["error"]
        assert a["P0"]==r.get("eform_proxy")
        assert not any(t is not None and not isfinite(t) for t in (a["P0"],a["ALIGNN"]))
        assert a["evidence"]==r["evidence_dir"]
        jpath=cpath=nat=normalized_structure_sha=None
        if r["full_reconstruction"]:
            jpath=Path(r["evidence_dir"])/r["structure_json"]
            cpath=jpath.with_suffix(".cif")
            decoded=read(jpath)
            normalized_structure_sha=sha256(json.dumps(decoded,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
            try: nat=cif_identity(decoded,tracked(cpath),r)
            except AssertionError as e: raise ValueError(f"CIF and frozen structure mismatch {cpath}") from e
            if a["reasonable"]:
                assert nat==a["natoms"] and r["composition"]==a["formula"] and r["elements"]==a["elements"]
        else:
            assert not r.get("structure_json")
        if a["reasonable"]:
            assert r["native_graph_ok"] and nat is not None
        nstatus=r["status"]
        observed=not nstatus.startswith("WATCHDOG_")
        normal=bool(g["slices"]) and g["readout_status"]=="OK"
        assert not (a["syntax"] and not normal) and not (r["native_graph_ok"] and not a["parse"])
        name=LABEL.get(config["method"],case if config["method"]=="Frozen" else config["method"])
        q=dict(a,edition=edition,seed=seed,arm=name,arm_code=config["method"],case=case,index=i,
               model_sha=config["sha256"],request_started=True,raw=g["slices"],normal_readout=normal,
               has_eos=g["first_eos"] is not None,first_eos=g["first_eos"],readout_status=g["readout_status"],rng=req["rng"],
               system=req["target_system"],dead_prefix=g["dead_step"] is not None,nodes=g["n_nodes"],
               native=r["native_graph_ok"],cif=str(cpath) if cpath else None,structure=str(jpath) if jpath else None,
               cif_natoms=nat,normalized_structure_sha=normalized_structure_sha,match_unknown=bool(a["ref_unknown"]),raw_native_observed=observed,
               reference_DFT_label=None,reference_DFT_status="NO_SAME_GENERATED_ENDPOINT_LABEL_IN_FROZEN_LEDGER",
               raw_receipt=str(rp),prediction_receipt=str(ap),
               stage_wall=r.get("stage_wall"),reconstruct_wall=r["wall_external_s"],reconstruct_cpu=r["worker_cpu_s"],
               reconstruct_error=r.get("error") or r.get("reconstruction_error"),graph_duplicates=g["duplicates"],
               rejected_top1=g["changed_top_choice"],masked_steps=g["masked_steps"],decode_this=g["decode_this"])
        output.append(q)
    reps=catalogue(output)
    actual={p:expected_metrics(output,p) for p in PROXIES}
    for p,z in actual.items():
        for m,v in z.items():
            prior=original["metrics"][p][m]
            assert (v is None and prior is None) or (v is not None and prior is not None and isclose(v,prior,abs_tol=1e-10)),(seed,case,p,m,v,prior)
    assert dict(Counter(r["status"] for r in output))==original["status_counts"]
    assert len(reps)==original["graph"]["e3_unique"]
    assert sum(r["raw_native_observed"] is False for r in output)<=n
    if summary is not None:
        for p,z in actual.items():
            for m,v in z.items():
                h=summary[f"{p}_{m}"]
                assert h=="" if v is None else isclose(float(h),v,abs_tol=1e-10),(seed,case,p,m)
        assert json.loads(summary["status_counts"])==original["status_counts"]
        assert summary["sha256"]==config["sha256"]
    return dict(edition=edition,seed=seed,case=case,arm=output[0]["arm"],arm_code=output[0]["arm_code"],
                config=config,rows=output,metrics=actual,prior=original,timing=timings)


def inputs():
    index()
    for d in SOURCES.values():
        tracked(d/"SHA256SUMS")
    summary=csv.DictReader(tracked(SOURCES[93]/"reports/P93_experiment_summary.csv").decode().splitlines())
    summaries={(int(r["seed"]),r["case"]):r for r in summary}
    tasks=[]
    dfts=list(csv.DictReader(tracked(P76/"manifests/P76R_formation_energy_labels.csv").decode().splitlines()))
    for edition,seed in [(92,9201),*((93,s) for s in SEEDS)]:
        folder=SOURCES[edition]/"runs"/str(seed)
        cases=read(folder/"test/configs/cases.json")
        owner=read(folder/"manifests/test_owners.json")
        if edition==92:
            owner=owner["selected"]
        assert set(owner.values())==set(cases)
        lock=read(folder/"test/configs/execution_lock.json")
        metrics=read(folder/"test/analysis/metrics.json")
        roster=read(folder/"manifests/test_requests.json")
        assert len(roster)==lock["requests_per_case"]==(500 if edition==93 else 300)
        assert len({r["request_id"] for r in roster})==len(roster)
        assert digest(folder/"test/configs/cases.json")==lock["cases_sha256"]
        assert digest(folder/"manifests/test_requests.json")==lock["roster_sha256"]
        for k,v in cases.items():
            tasks.append((edition,seed,k,v,roster,metrics[k],summaries.get((seed,k))))
    assert len(tasks)==19
    return tasks,dfts


def save_input_index(path):
    write_csv(path,(dict(path=k,sha256=digest,frozen_parent_sha256=prior,parent_seal_verified=prior is not None)
                    for k,(digest,prior) in sorted(SEEN.items())))


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    tasks,dft_labels=inputs()
    with ThreadPoolExecutor(max_workers=12) as pool:
        data=list(pool.map(audit_cell,tasks))
    tracked(P76/"src/data76r.py")
    dft_keys={x["final_structure_sha256"] for x in dft_labels}
    endpoint_sha={r["normalized_structure_sha"] for c in data for r in c["rows"] if r["structure"]}
    assert not endpoint_sha.intersection(dft_keys)
    dump(HOME/"manifests/dft_binding_audit.json",dict(label_rows=len(dft_labels),label_structures=len(dft_keys),
        generated_files=sum(bool(r["structure"]) for c in data for r in c["rows"]),
        matching_serialized_structure_sha=sorted(endpoint_sha.intersection(dft_keys)),
        serialization="Sorted compact structure JSON, same settings as frozen P76R data76r.json_bytes",
        no_generated_endpoint_DFT_key_in_frozen_P92_or_P93=True,
        scope="Direct label identity present in artifacts. Structure matching to a relaxed reference is not a DFT label transfer."))
    weights={Path(c["config"]["path"]):c["config"]["sha256"] for c in data}
    for p in weights:
        if not p.is_file():
            raise FileNotFoundError(p)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda f:tracked(f,raw=False),weights))
    assert all(SEEN[str(p.resolve())][0]==v for p,v in weights.items())
    dump(HOME/"manifests/endpoint_audit.json",data)
    save_input_index(HOME/"manifests/P94_endpoint_inputs.csv")
    print("PASS",[(k,sum(len(c["rows"]) for c in data if c["edition"]==k)) for k in (92,93)],
          "SHA-verified weight files",len(weights),"DFT direct matches",len(endpoint_sha.intersection(dft_keys)),flush=True)


if __name__=="__main__":
    main()
