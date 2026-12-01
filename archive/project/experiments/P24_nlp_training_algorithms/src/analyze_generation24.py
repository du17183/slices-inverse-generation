"""Use the frozen P17 geometry, novelty, proxy, and diversity definitions."""
from collections import defaultdict
import csv
import json

from analysis_p17 import (SpacegroupAnalyzer, Structure, StructureMatcher, aggregate, fingerprint,
                          parse, read_training, reduce_structure)
import numpy as np

from common24 import HERE, read, write
from stat24 import ARMS, CFG, SEED, paired


def analyze():
    train=read_training()
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True)
    by_arm={}
    rows=[]
    timing={}
    for arm in ARMS:
        parent=HERE/"runs"/str(SEED)/arm/"generation"
        receipt=read(parent/"timing.json")
        for dec in ("C0","C2"):
            representatives=defaultdict(list)
            one_arm=[]
            cached=receipt["seconds"]
            timing[arm,dec]=sum(v for k,v in cached.items() if k.startswith(dec))
            for index in range(CFG["sample_count"]//CFG["sample_batch"]):
                gen=parent/f"{dec}_{index}.jsonl"
                out=gen.with_suffix("")/"evaluation"
                raw=[json.loads(x) for x in gen.read_text().splitlines()]
                structures=read(out/"outcomes.json")
                proxies=[json.loads(x) for x in (out/"proxy.jsonl").read_text().splitlines()]
                for a,r,p in zip(raw,structures,proxies,strict=True):
                    assert a["sample_id"]==p["sample_id"]==r["sample_id"]
                    assert a["token_ids"]==r["token_ids"] and len(a["token_ids"])==415
                    assert a["weight_sha"]==receipt["weight_sha"]
                    row={k:a.get(k) for k in ("sample_id","condition","target_system","rng_seed","candidate_id",
                                              "first_eos","content_tokens","masked_steps","dead_step","n_nodes")}
                    row.update(arm=arm,decoder=dec,weight_sha=a["weight_sha"],
                        syntax=r["syntax_valid"],parsed=r["parse_ok"],graph=r["native_graph_ok"],
                        reconstructed=r["full_reconstruction"],reasonable=r["reasonable"],hit=p["hit"],
                        unique=False,novel_unique=False,coverage=False,fingerprint=None,
                        evaluated_sys=None,composition=r.get("composition"),proxy_status=p["status"],
                        proxy_values=p["values"],proxy_errors=p["errors"],absolute_errors=p.get("absolute_errors",{}),
                        recon_status=r["status"],error=r.get("error"),
                        stage_times=r["stage_wall"],cpu_wall_s=r["wall_s"],proxy_wall_s=p["wall_s"])
                    if r["parse_ok"]:
                        _,_,atoms,_,present=parse(a["slices"].split())
                        row["coverage"]=len(present)==len(atoms)
                    if r["reasonable"]:
                        s=reduce_structure(Structure.from_dict(read(out/r["structure_json"])))
                        label=s.composition.reduced_formula
                        cluster=representatives[label]
                        row["unique"]=not any(matcher.fit(s,x) for x in cluster)
                        if row["unique"]:
                            cluster.append(s)
                            row["novel_unique"]=not any(matcher.fit(s,x) for x in train[label])
                        try:
                            row["evaluated_sys"]=SpacegroupAnalyzer(s,symprec=.01,angle_tolerance=5).get_crystal_system()
                        except Exception as exc:
                            row["symmetry_error"]=repr(exc)
                        try:
                            row["fingerprint"]=fingerprint(s)
                        except Exception as exc:
                            row["fingerprint_error"]=repr(exc)
                    one_arm.append(row)
            assert len(one_arm)==CFG["sample_count"]
            rows.extend(one_arm)
            by_arm[arm,dec]=one_arm
    write(HERE/"data/per_request.json",rows)
    assert len({r["sample_id"] for r in rows})==len(rows)
    metrics=[]
    effects={}
    for (arm,dec), rr in by_arm.items():
        for x,y in zip(rr,by_arm["I0",dec],strict=True):
            assert all(x[k]==y[k] for k in ("candidate_id","condition","target_system","rng_seed"))
        summary=aggregate(rr,timing[arm,dec],{"seed":SEED,"task":CFG["task"],"arm":arm,"decoder":dec})
        metrics.append(summary)
        if arm=="I2":
            effects[dec]={}
            for base in ("I0","I1","M0"):
                effects[dec][base]={}
                for key in ("reasonable","unique","hit"):
                    observed=np.asarray([int(a[key])-int(b[key]) for a,b in
                                        zip(rr,by_arm[base,dec],strict=True)])
                    per_batch=observed.reshape(-1,CFG["sample_batch"]).mean(1)
                    rng=np.random.default_rng(CFG["bootstrap"]["seed"])
                    picks=rng.integers(len(per_batch),size=(CFG["bootstrap"]["reps"],len(per_batch)))
                    interval=np.percentile(per_batch[picks].mean(1),[2.5,97.5]).tolist()
                    effects[dec][base][key]={"paired_delta_pp":float(100*observed.mean()),
                        "interval_pp":[100*x for x in interval],"blocks":len(per_batch)}
    return metrics,effects


def budget():
    ratios={}
    for mode in ("equal_real_tokens","equal_train_time"):
        rows={arm:read(HERE/"data"/f"{mode}_{arm}.json") for arm in ARMS}
        ratios[mode]={"levels":{arm:{k:v for k,v in row.items() if k not in ("performed","groups","gpu")}
                        for arm,row in rows.items()},
                      "comparisons":{arm:{k:paired(rows["I2"]["groups"],rows[arm]["groups"],k)
                            for k in ("long","full","eos")} for arm in ARMS if arm!="I2"}}
    return ratios


def main():
    generation,effects=analyze()
    timings=budget()
    write(HERE/"data/generation_results.json",{"metrics":generation,"contrasts":effects})
    write(HERE/"data/matched_budget_results.json",timings)
    curve=list(csv.DictReader((HERE/"data/validation_curve.csv").open()))
    items=[]
    for row in curve:
        items.append(dict(stage="equal_updates",seed=SEED,**row))
    for baseline,mode in timings.items():
        for arm,row in mode["levels"].items():
            for key,v in row["metrics"].items():
                items.append(dict(stage=baseline,seed=SEED,arm=arm,step=row["steps"],metric=key,**v,
                                  supervised_tokens=row["supervised"],gpu_train_s=row["train_s"]))
    for row in generation:
        arm,dec=row["arm"],row["decoder"]
        for key,v in row.items():
            if isinstance(v,(float,int)) and key!="seed":
                items.append(dict(stage="generation",seed=SEED,arm=arm,decoder=dec,metric=key,value=v))
    for dec, comps in effects.items():
        for base, values in comps.items():
            for key,result in values.items():
                items.append(dict(stage="generation_contrast",seed=SEED,arm="I2",baseline=base,
                    decoder=dec,metric=key,value=result["paired_delta_pp"],
                    ci_lower=result["interval_pp"][0],ci_upper=result["interval_pp"][1]))
    items.append(dict(stage="pilot_gate",seed=SEED,arm="SLM",metric="status",value="BLOCKED"))
    fields=list(dict.fromkeys(field for row in items for field in row))
    with (HERE/"reports/P24_experiment_summary.csv").open("x") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(items)


if __name__=="__main__":
    main()
