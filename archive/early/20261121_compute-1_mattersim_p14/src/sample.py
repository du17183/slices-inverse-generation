import collections
import json
import math
import shutil

import numpy as np
from scipy.stats import rankdata

from dataset import ROOT, csv_out
from structure_metrics import load, sha, state_sha, as_atoms, write_json
from pymatgen.io.ase import AseAtomsAdaptor


def fnum(x):
    try:
        return float(x)
    except (ValueError,TypeError):
        return 0.


def main():
    cfg=load(ROOT/"sampling/sampling_config.json")
    rng=np.random.default_rng(cfg["seed"])
    reps=load(ROOT/"audit/eligible_representatives.json")
    scores={}
    for file in sorted((ROOT/"sampling").glob("screen_*.jsonl")):
        for row in map(json.loads,file.read_text().splitlines()):
            key=row["structure_id"]
            assert key not in scores
            scores[key]=row
    assert len(reps)==len(scores)
    by_id={r["structure_id"]:r for r in reps}
    mapping={}
    pools={}
    def put(name,keys):
        p=list(keys)
        assert all(x not in mapping for x in p)
        pools[name]=p
        mapping.update({x:name for x in p})
    ranked=sorted((k for k,v in scores.items() if v["status"]=="PASS"),key=lambda k:(scores[k]["score"],k))
    if not ranked:
        raise RuntimeError("Prescreen produced zero finite backend pairs; reject systematic prescreen failure")
    cut=len(ranked)//5
    put("high_disagreement", ranked[-cut:] if cut else [])
    put("low_disagreement", ranked[:cut])
    remaining=[k for k in by_id if k not in mapping]
    features=np.array([[by_id[k]["nat"],len(by_id[k]["elements"].split(";")),
                       fnum(by_id[k]["raw_graph_edges"])/by_id[k]["nat"],
                       by_id[k]["mean_coordination"],by_id[k]["cell_condition"]] for k in remaining])
    complex_rank=np.mean(rankdata(features,axis=0),axis=1)
    complexity=dict(zip(remaining,map(float,complex_rank)))
    leaders=sorted(remaining,key=lambda k:(complexity[k],k))[-(len(remaining)//3):]
    for i,chunk in enumerate(np.array_split(sorted(leaders,key=lambda k:(by_id[k]["nat"],k)),3)):
        put(f"complex_{i+1}",map(str,chunk))
    element_counts=collections.Counter(e for r in reps for e in r["elements"].split(";"))
    put("rare",[k for k,v in by_id.items() if k not in mapping and (
        any(element_counts[e]<=25 or e=="Ag" for e in v["elements"].split(";")) or v["f_block"]=="True")])
    def merit(k):
        x=by_id[k]
        return math.hypot((float(x["terminal_formation_energy_ml_eV_atom"])-float(x["target_eform"]))/.35,
            (float(x["terminal_bandgap_alignn_eV"])-float(x["target_gap"]))/.35)
    val=sorted((k for k,v in by_id.items() if k not in mapping and v["both_proxies_and_targets"]),key=lambda k:(merit(k),k))
    put("valuable",val[:math.ceil(len(val)/2)])
    put("random",[k for k in by_id if k not in mapping])
    wants=cfg["requested_counts"].copy()
    wants.update({f"complex_{i}":4 for i in (1,2,3)})
    selections={}
    shortage={}
    for name,rows in pools.items():
        want=wants[name]
        if name=="random":
            want+=sum(shortage.values())
        actual=min(len(rows),want)
        if actual<want:
            shortage[name]=want-actual
        selections[name]=sorted(map(str,rng.choice(np.array(rows),size=actual,replace=False))) if rows else []
    if sum(map(len,selections.values()))!=64:
        write_json(ROOT/"sampling/shortfall.json",shortage)
        raise RuntimeError("Frozen predicates and fallback could not form 64")
    frame=[]; chosen=[]
    for name, p in pools.items():
        selected=set(selections[name])
        for k in sorted(p):
            q=by_id[k]
            r={**q,"stratum":name,"selection_pi":len(selected)/len(p),"stratum_N":len(p),"stratum_n":len(selected),
               "screen_status":scores[k]["status"], "sampling_score":scores[k].get("score"),
               "prescreen_force_vector_rmse_eV_A":scores[k].get("force_vector_rmse"),
               "prescreen_stress_component_rmse_GPa":scores[k].get("stress_component_rmse"),
               "complexity_rank_mean":complexity.get(k), "selected":k in selected}
            frame.append(r)
            if k in selected:
                out=ROOT/"structures/original"/k
                out.mkdir()
                shutil.copyfile(r["cif"],out/"input.cif")
                assert sha(out/"input.cif")==r["cif_sha256"]
                a=as_atoms(out/"input.cif")
                assert state_sha(a)==r["state_sha256"]
                write_json(out/"input.json",AseAtomsAdaptor.get_structure(a).as_dict())
                chosen.append(r)
    assert len({r["structure_id"] for r in chosen})==len({r["cif_sha256"] for r in chosen})==64
    write_json(ROOT/"sampling/manifest.json",chosen)
    csv_out("sampling/P14_Stratified_Sampling.csv",chosen)
    csv_out("sampling/population_strata.csv",frame)
    audit=dict(pool_counts={p:len(x) for p,x in pools.items()},draws={p:len(x) for p,x in selections.items()},shortage=shortage,
               prescreen_success=len(ranked),prescreen_fail=len(reps)-len(ranked),
               size_min=min(r["nat"] for r in chosen),size_max=max(r["nat"] for r in chosen),
               element_count=len({e for r in chosen for e in r["elements"].split(";")}),
               chemical_systems=len({r["elements"] for r in chosen}))
    write_json(ROOT/"sampling/sampling_summary.json",audit)
    print(json.dumps(audit),flush=True)


if __name__=="__main__":
    main()
