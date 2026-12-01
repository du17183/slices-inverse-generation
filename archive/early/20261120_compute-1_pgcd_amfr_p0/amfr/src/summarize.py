"""Summarize actual input-level work and quality without imputing missing endpoints."""
import json
from collections import Counter
from pathlib import Path
import numpy as np

cfg = json.loads(Path("amfr/configs/protocol.json").read_text())
p = Path("amfr/profiling")


def rows(name):
    return [json.loads(line) for line in (p/name).open()]


def desc(values):
    if not values:
        return None
    points = np.quantile(values,[0,.5,.9,.95,1]).tolist()
    return {"n":len(values),"mean":float(np.mean(values)),
            **dict(zip(("min","median","p90","p95","max"),points,strict=True))}


def profile(source):
    ok = [x for x in source if x["status"]=="HANDOFF"]
    timing = {}
    for key in ("stage1_seconds","gfn_targets_seconds","lbfgs_seconds","lbfgs_funcalls","lbfgs_nit","objective_final"):
        timing[key] = desc([r["timings"][key] for r in ok if key in r["timings"]])
    timing["stage2_seconds"] = desc([r["timings"]["stage12_seconds"]-r["timings"]["stage1_seconds"] for r in ok])
    timing["stage12_trial_wall"] = desc([r["wall_seconds"] for r in source])
    return {"n":len(source),"handoff":len(ok),"failed":[r["id"] for r in source if r["status"]!="HANDOFF"],
            "native_lbfgs_return":Counter(str(r["timings"].get("lbfgs_warnflag")) for r in ok),"timing":timing,
            **{key:desc([r[key] for r in ok]) for key in
               ("stage2_min_distance","stage1_cell_condition","stage2_cell_condition")}}


def by_arm(source, early):
    out = {}
    for arm in ("B0","B1","B2","B3"):
        measured = [r["arms"][arm] for r in source if arm in r["arms"]]
        if not measured:
            continue
        rec = {"n":len(source),"attempts":len(measured),
               "returned":sum(r["status"]=="RETURNED" for r in measured),
               "routes":Counter(r.get("route","") for r in measured),
               "retry":sum(r.get("retry",0) for r in measured)}
        for k in ("qualified","match","converged","crystal_hit"):
            rec[k] = sum(r.get(k,False) for r in measured)
        for k in ("max_force","max_abs_stress","steps","min_distance","seconds","routing_compute_seconds",
                  "evaluation_seconds","matcher_rms_normalized","energy_eV_atom"):
            rec[k] = desc([r[k] for r in measured if r.get(k) is not None])
        cost = sum(early[r["id"]]["wall_seconds"] for r in source)+sum(r["routing_compute_seconds"] for r in measured)
        rec.update(total_input_pipeline_seconds=cost,seconds_per_qualified=cost/rec["qualified"] if rec["qualified"] else None)
        out[arm] = rec
    return out


def paired(source, early):
    rng = np.random.default_rng(cfg["stats"]["seed"])
    out = {}
    for arm in ("B1","B3"):
        data = []
        energy = []
        for r in source:
            a,b = (r["arms"].get(k,{}) for k in (arm,"B0"))
            fixed = early[r["id"]]["wall_seconds"]
            data.append([fixed+a.get("routing_compute_seconds",0.),fixed+b.get("routing_compute_seconds",0.),
                         *(int(a.get(key,False))-int(b.get(key,False)) for key in ("match","qualified","converged"))])
            if a.get("qualified") and b.get("qualified"):
                energy.append(a["energy_eV_atom"]-b["energy_eV_atom"])
        data = np.array(data)
        boot = data[rng.integers(0,len(data),(cfg["stats"]["replicates"],len(data)))].mean(1)
        point = data.mean(0)
        point[0] = 1-point[0]/point[1]
        boot[:,0] = 1-boot[:,0]/boot[:,1]
        out[arm] = {k:{"point":float(point[i]),"CI95":np.quantile(boot[:,i],[.025,.975]).tolist()} for k,i in
                    zip(("wall_saving","match_delta","qualified_delta","converged_delta"),(0,2,3,4),strict=True)}
        if energy:
            e=np.array(energy)
            eboot=e[rng.integers(0,len(e),(cfg["stats"]["replicates"],len(e)))].mean(1)
            out[arm]["joint_qualified_energy_delta"]={"n":len(e),"point":float(e.mean()),"CI95":np.quantile(eboot,[.025,.975]).tolist()}
    return out


full = rows("full_stage12.jsonl")
manifest = rows("cohort.jsonl")
result = {"CPU_full_profile":{split: profile([r for r in full if split=="all" or r["split"]==split])
                              for split in ("all","train","val")},
          "cohort_kind":{k:Counter(str(r[k]) for r in manifest) for k in
                         ("periodic_rank","components","system","n","n_elements","max_degree")},
          "gpu_numeric_gate":{}}
for name, path in (("default","smoke_stage3.jsonl"),("det","smoke_det_stage3.jsonl")):
    if (p/path).exists():
        source=rows(path)
        early={r["id"]:r for r in rows("smoke_stage12.jsonl")}
        result["gpu_numeric_gate"][name] = {
            "n":len(source),"passed":sum(r.get("official_split_match",False) for r in source),
            "mismatches":[r["id"] for r in source if not r.get("official_split_match",False)],
            "arms":by_arm(source,early)}
if (p/"full_det_stage3.jsonl").exists():
    stage3=rows("full_det_stage3.jsonl")
    early={r["id"]:r for r in full}
    result["full_comparison"]={}
    for split in ("val","train"):
        source=[r for r in stage3 if r["split"]==split]
        if source:
            result["full_comparison"][split]={"arms":by_arm(source,early),"paired":paired(source,early)}
    result["full_stage3_n"]=len(stage3)
with Path("amfr/results/metrics.json").open("x") as stream:
    json.dump(result,stream,indent=2)
