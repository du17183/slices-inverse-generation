"""Account for all candidates and estimate paired seed- and batch-level contrasts."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics
import warnings

from ase.neighborlist import neighbor_list
import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial.distance import pdist

from core import HERE, ROOT, PLAN, TASKS, dump, read, sha
from structure_eval import cases, input_rows, result_path
from audit import parse

PROPERTIES=("formation_energy_per_atom","band_gap")
ARM_ORDER=("M0","M1","M2","M3","M4")
DIFFS=(("M2","M1"),("M3","M2"),("M3","M1"),("M4","M1"),("M3","M4"),("M1","M0"))
TRAIN_SEEDS=PLAN["stages"]["train_seeds"]
DECODE=PLAN["decoders"]
BATCHES=range(5)
HIST_EDGES=np.linspace(0.,2.5,17)


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def csv_write(path,rows):
    with (HERE/path).open("x",newline="") as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        tab=csv.DictWriter(f,fieldnames=fields)
        tab.writeheader()
        tab.writerows({k:json.dumps(x,ensure_ascii=False) if isinstance(x,(list,dict)) else x
                       for k,x in r.items()} for r in rows)


def fingerprint(structure):
    atoms=AseAtomsAdaptor.get_atoms(structure)
    scale=(structure.volume/len(structure))**(1./3.)
    ds=neighbor_list("d",atoms,2.5*scale,self_interaction=False)/scale
    hist=np.histogram(ds,HIST_EDGES)[0]
    if hist.sum()==0:
        raise ValueError("Periodic neighbor fingerprint is empty")
    lengths=np.sort(structure.lattice.abc)/(structure.volume**(1./3.))
    angles=np.sort(structure.lattice.angles)/180
    return np.concatenate((np.sqrt(hist/hist.sum()),np.log(lengths),angles)).tolist()


def reduce_structure(s):
    return s.get_reduced_structure(reduction_algo="niggli").get_sorted_structure()


def read_training():
    train=defaultdict(list)
    raw=read(ROOT/"data/raw/cifs_filtered.json")
    with (ROOT/"data/metadata/structure_groups.csv").open() as f:
        for x in csv.DictReader(f):
            if x["split"]=="train":
                s=reduce_structure(Structure.from_str(raw[int(x["source_cif_index"])]["cif"],fmt="cif"))
                train[s.composition.reduced_formula].append(s)
    assert sum(len(x) for x in train.values())==1903
    return train


def collect():
    trains=read_training()
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True)
    representatives=defaultdict(list)
    timings={}
    results={}
    seen=set()
    for key in cases():
        task,seed,arm,dec,batch=key
        path=result_path(key)
        output=path/"evaluation"
        raw=input_rows(path)
        structure=read(output/"outcomes.json")
        property_rows=json_lines(output/"proxy.jsonl")
        assert len(raw)==len(structure)==len(property_rows)==20
        model_key=task,seed,arm
        if model_key not in timings:
            timings[model_key]=read(path.parent/"timing.json")
        rows=[]
        for a,r,p in zip(raw,structure,property_rows,strict=True):
            name=a["sample_id"]
            assert name==r["sample_id"]==p["sample_id"] and name not in seen
            assert a["token_ids"]==r["token_ids"] and len(a["token_ids"])==415
            assert a["weight_sha"]==timings[model_key]["weight_sha"]
            seen.add(name)
            row={k:a[k] for k in ("sample_id","condition","target_system","rng_seed","candidate_id","weight_sha",
                                  "first_eos","content_tokens","masked_steps","dead_step","n_nodes")}
            row.update(task=task,training_seed=seed,model=arm,decoder=dec,batch=batch,
                       syntax=r["syntax_valid"],parsed=r["parse_ok"],graph=r["native_graph_ok"],
                       reconstructed=r["full_reconstruction"],reasonable=r["reasonable"],hit=p["hit"],
                       window_hit=p["window_hit"],proxy_status=p["status"],absolute_errors=p.get("absolute_errors",{}),
                       proxy_values=p["values"],proxy_errors=p["errors"],
                       recon_status=r["status"],error=r.get("error"),
                       stage_times=r["stage_wall"],cpu_wall_s=r["wall_s"],proxy_wall_s=p["wall_s"],
                       coverage=False,unique=False,novel_unique=False,evaluated_sys=None,composition=r.get("composition"),
                       fingerprint=None,fingerprint_error=None,structure_path=None)
            if row["parsed"]:
                _,_,atoms,_,present=parse(a["slices"].split())
                row["coverage"]=len(present)==len(atoms)
            if row["reconstructed"]:
                row["structure_path"]=str((output/r["structure_json"]).relative_to(HERE))
            if row["reasonable"]:
                s=reduce_structure(Structure.from_dict(read(HERE/row["structure_path"])))
                formula=s.composition.reduced_formula
                cluster=representatives[task,seed,arm,dec,formula]
                row["unique"]=not any(matcher.fit(s,prior) for prior in cluster)
                if row["unique"]:
                    cluster.append(s)
                    row["novel_unique"]=not any(matcher.fit(s,prior) for prior in trains[formula])
                try:
                    row["evaluated_sys"]=SpacegroupAnalyzer(s,symprec=.01,angle_tolerance=5).get_crystal_system()
                except Exception as exc:
                    row.update(evaluated_sys="unknown",symmetry_error=repr(exc))
                try:
                    row["fingerprint"]=fingerprint(s)
                except Exception as exc:
                    row["fingerprint_error"]=repr(exc)
            rows.append(row)
        results[key]=rows
    assert len(seen)==7800
    for task,seed,arm,dec,batch in results:
        rows=results[task,seed,arm,dec,batch]
        reference=results[task,seed,"M0","C0",batch]
        for a,b in zip(rows,reference,strict=True):
            assert all(a[k]==b[k] for k in ("rng_seed","candidate_id","target_system","condition"))
    return results,timings


def avg(values):
    return statistics.mean(values) if values else None


def div(rows):
    values=[r["fingerprint"] for r in rows if r["fingerprint"] is not None]
    if len(values)<2:
        return None,len(values)
    return float(pdist(np.array(values),"euclidean").mean()),len(values)


def aggregate(rows,seconds,meta):
    n=len(rows)
    valid=[r for r in rows if r["reasonable"]]
    n_valid=len(valid)
    hit=sum(r["hit"] for r in rows)
    cpu=sum(r["cpu_wall_s"] for r in rows)
    stages={k:sum(r["stage_times"][k] for r in rows) for k in rows[0]["stage_times"]}
    unique=sum(r["unique"] for r in rows)
    novel=sum(r["novel_unique"] for r in rows)
    f,nfp=div(valid)
    result=dict(meta,n=n,reasonable=n_valid,hit=hit,unique=unique,novel_unique=novel,
                hit_all_pct=100*hit/n,hit_valid_pct=100*hit/n_valid if n_valid else None,
                gpu_infer_s=seconds,cpu_full_service_s=cpu,cpu_proxies_s=sum(r["proxy_wall_s"] for r in rows),
                **stages,reasonable_per_gpu_min=60*n_valid/seconds,unique_per_gpu_min=60*unique/seconds,
                reasonable_per_service_min=60*n_valid/(seconds+cpu),unique_per_service_min=60*unique/(seconds+cpu),
                fingerprint_mean_distance=f,fingerprint_valid_n=nfp,composition_counts=dict(Counter(r["composition"] for r in valid)),
                crystal_system_counts=dict(Counter(r["evaluated_sys"] for r in valid)),
                matches_actual_crystal_system=sum(r["evaluated_sys"]==r["target_system"] for r in valid),
                missing_proxy=sum(r["proxy_status"]=="PROXY_FAIL" for r in rows),
                dead=sum(r["dead_step"] is not None for r in rows),token_mean=avg([r["content_tokens"] for r in rows]))
    for k in ("syntax","parsed","coverage","graph","reconstructed","reasonable","unique"):
        result[k]=sum(r[k] for r in rows)
        result[k+"_pct"]=100*result[k]/n
    for p in PROPERTIES:
        vs=[r["absolute_errors"][p] for r in valid if p in r["absolute_errors"]]
        result[p+"_mae"]=avg(vs)
        result[p+"_mae_n"]=len(vs)
    return result


def batches(results,task,arm,decoder,seeds):
    return [r for seed in seeds for i in BATCHES for r in results[task,seed,arm,decoder,i]]


def aggregate_all(results,timings):
    output=[]
    for task in TASKS:
        for arm in ARM_ORDER[:5 if task=="joint" else 4]:
            for decoder in DECODE:
                for seeds in ([seed] for seed in TRAIN_SEEDS):
                    secs=sum(timings[task,s,arm]["seconds"][f"{decoder}_{i}"] for s in seeds for i in BATCHES)
                    output.append(aggregate(batches(results,task,arm,decoder,seeds),secs,
                                            dict(task=task,model=arm,decoder=decoder,train_seed=seeds[0])))
                secs=sum(timings[task,s,arm]["seconds"][f"{decoder}_{i}"] for s in TRAIN_SEEDS for i in BATCHES)
                output.append(aggregate(batches(results,task,arm,decoder,TRAIN_SEEDS),secs,
                                        dict(task=task,model=arm,decoder=decoder,train_seed="ALL")))
    return output


def sum_stat(rows,metric):
    if metric=="hit_valid":
        return sum(r["hit"] for r in rows),sum(r["reasonable"] for r in rows)
    if metric in PROPERTIES:
        values=[r["absolute_errors"][metric] for r in rows if r["reasonable"] and metric in r["absolute_errors"]]
        return sum(values),len(values)
    return sum(r[metric] for r in rows),len(rows)


def safe_div(num,den):
    return np.divide(num,den,out=np.full(np.shape(num),np.nan),where=den!=0)


def ci(x,reps):
    vals=x[np.isfinite(x)]
    return [float(v) for v in np.quantile(vals,[.025,.975])] if len(vals)>=.95*reps else [None,None]


def paired(results):
    rng=np.random.default_rng(PLAN["bootstrap_seed"])
    k=PLAN["bootstrap_reps"]
    all_rows=[]
    interactions=[]
    for task in TASKS:
        for seeds in ([42],[43],[44],TRAIN_SEEDS):
            n=len(seeds)
            si=rng.integers(0,n,(k,n,1))
            bi=rng.integers(0,5,(k,n,5))
            joint={}
            for dec in DECODE:
                for a,b in DIFFS:
                    if "M4" in (a,b) and task!="joint":
                        continue
                    for metric in ("hit","hit_valid","reasonable","unique","reconstructed",*PROPERTIES):
                        estimates=[]
                        boot=[]
                        for m in (a,b):
                            values=np.array([[sum_stat(results[task,s,m,dec,j],metric) for j in BATCHES] for s in seeds],dtype=float)
                            num,den=values.sum(axis=(0,1))
                            estimates.append(float(num/den) if den else None)
                            sample=values[si,bi].sum(axis=(1,2))
                            boot.append(safe_div(sample[:,0],sample[:,1]))
                        x,y=estimates
                        scale=1 if metric in PROPERTIES else 100
                        difference=(x-y)*scale if x is not None and y is not None else None
                        relative=(x/y-1)*100 if x is not None and y else None
                        dr=ci((boot[0]-boot[1])*scale,k)
                        rr=ci((safe_div(boot[0],boot[1])-1)*100,k)
                        if metric in ("hit","hit_valid","reasonable","unique"):
                            joint[dec,a,b,metric]=(difference,(boot[0]-boot[1])*scale)
                        all_rows.append(dict(task=task,train_seed=seeds[0] if n==1 else "ALL",decoder=dec,arm=a,
                                             baseline=b,metric=metric,scale="absolute units" if scale==1 else "pp",
                                             estimate=difference,lo=dr[0],hi=dr[1],relative_pct=relative,
                                             relative_lo=rr[0],relative_hi=rr[1],paired_seeds=n))
            for dec,a,b,metric in joint:
                if dec!="C2":
                    continue
                right,right_boot=joint["C2",a,b,metric]
                left,left_boot=joint["C0",a,b,metric]
                lower,upper=ci(right_boot-left_boot,k)
                interactions.append(dict(task=task,train_seed=seeds[0] if n==1 else "ALL",arm=a,baseline=b,
                    metric=metric,estimate=None if right is None or left is None else right-left,lo=lower,hi=upper))
    return all_rows,interactions


def read_training_metrics():
    rows=[]
    for fp in sorted((HERE/"runs").glob("*/*/*/training.json")):
        task,seed,arm=fp.parts[-4:-1]
        d=read(fp)
        config=read(fp.parent/"config.json")
        report=dict(task=task,train_seed=int(seed),model=arm,steps=d["steps"],wall_s=d["train_wall_s"],
                    n_params=config["parameters"],validation_start=d["before"]["content_eos_ce"],validation_final=d["after"]["content_eos_ce"],
                    first50=d["first50"],last50=d["last50"],checkpoint=d["weight_sha"],
                    passed=d["passed"],checks=d["checks"],qa=d["activation_summary"])
        assert sha(fp.parent/"model.pt")==d["weight_sha"] and d["steps"]==500
        if arm in ("M2","M3","M4"):
            ref=fp.parent.parent/"M1/train_permutations.json"
            assert sha(ref)==sha(fp.parent/"train_permutations.json")
        rows.append(report)
    assert len(rows)==30
    return rows


def decision(ag,effects):
    idx={(r["task"],r["train_seed"],r["model"],r["decoder"]):r for r in ag}
    effect={(r["task"],r["train_seed"],r["arm"],r["baseline"],r["decoder"],r["metric"]):r for r in effects}
    def value(a,b,d):
        def v(metric,seed="ALL"):
            return effect["joint",seed,a,b,d,metric]
        ca=idx["joint","ALL",a,d]
        cb=idx["joint","ALL",b,d]
        signals=[v("hit_valid",s)["estimate"] for s in TRAIN_SEEDS]
        checks=dict(valid_hit_ci=v("hit_valid")["lo"] is not None and v("hit_valid")["lo"]>0,
                    all_hit_not_lower=v("hit")["estimate"] is not None and v("hit")["estimate"]>=0,
                    reasonable_guard=v("reasonable")["estimate"]>-5,
                    diversity_guard=ca["fingerprint_mean_distance"]>.9*cb["fingerprint_mean_distance"],
                    two_seed_direction=sum(x is not None and x>0 for x in signals)>=2)
        return dict(checks=checks,passes=all(checks.values()),seed_point_effect=signals)
    return {f"{a}-{b}":{d:value(a,b,d) for d in DECODE} for a,b in (("M2","M1"),("M3","M2"),("M3","M4"))}


def benchmark_unique():
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True)
    counts={}
    for workers in (1,PLAN["reference_cpu_workers"]):
        label=f"benchmark_{workers:02d}"
        data=read(HERE/"data"/f"{label}.json")
        seen=defaultdict(list)
        for row in data["results"]:
            if not row["reasonable"]:
                continue
            key=(row["task"],str(row["train_seed"]),row["model_arm"],row["arm"])
            folder=HERE/"data"/label/Path(*key)
            s=reduce_structure(Structure.from_dict(read(folder/row["structure_json"])))
            group=seen[(*key,s.composition.reduced_formula)]
            if not any(matcher.fit(s,prev) for prev in group):
                group.append(s)
        counts[str(workers)]=sum(len(x) for x in seen.values())
    return counts


def prepare():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=UserWarning,module="pymatgen")
        rows,timing=collect()
    ag=aggregate_all(rows,timing)
    eff,interactions=paired(rows)
    tr=read_training_metrics()
    heldout=[]
    for task,seed,arm in timing:
        receipt=read(HERE/"runs"/task/str(seed)/arm/"generation/heldout_condition_response.json")
        heldout.append(dict(task=task,seed=seed,model=arm,**receipt))
    verdict=decision(ag,eff)
    csv_write("data/P17_per_request.csv",[r for all_rows in rows.values() for r in all_rows])
    csv_write("reports/P17_experiment_summary.csv",ag)
    csv_write("data/P17_paired_effects.csv",eff)
    csv_write("data/P17_decoder_interaction.csv",interactions)
    csv_write("data/P17_training.csv",tr)
    csv_write("data/P17_heldout_conditions.csv",heldout)
    result=dict(aggregate=ag,effects=eff,interactions=interactions,
                training=tr,heldout=heldout,verdict=verdict)
    dump(HERE/"runtime/paired_analysis.json",result)
    print(json.dumps(verdict,ensure_ascii=False,indent=2),flush=True)
    return result


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--prepare-only",action="store_true")
    opts=cli.parse_args()
    staged=HERE/"runtime/paired_analysis.json"
    result=read(staged) if staged.exists() else prepare()
    if not opts.prepare_only:
        result["benchmark_unique"]=benchmark_unique()
        dump(HERE/"data/final_results.json",result)


if __name__=="__main__":
    main()
