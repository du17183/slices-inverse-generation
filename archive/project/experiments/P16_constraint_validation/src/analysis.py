"""Produce paired inference and structural reuse metrics from immutable P16 endpoints."""
from collections import Counter, defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import statistics
import warnings

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from audit import parse
from freeze import ARMS, P14, ROOT, TASKS, read_lines

PLAN = json.loads((ROOT/"configs/design.json").read_text())
TRAINS = (42,43,44)
METRICS = ("reasonable","reconstruct","coverage","parse","graph","hit")
BASELINES = (("C2","C0"),("C1","C0"),("N1","C0"),("N2","N1"),("C2","N2"),("C3","C2"))
PROPS = {"formation_energy_per_atom":"eform", "band_gap":"gap"}


def object_json(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT/path).open("x",newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(set,list,dict)) else v
                     for k,v in row.items()} for row in rows)


def write_json(path, obj):
    with (ROOT/path).open("x") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def collect():
    records = {arm:{} for arm in ARMS}
    timings = {}
    for block in PLAN["blocks"]:
        name = block["id"]
        folder = ROOT/"runs"/name
        T = object_json(folder/"timing.json")
        assert set(T["seconds"]) == set(ARMS) and T["physical_forwards_per_arm"] == PLAN["horizon"]
        timings[name] = T
        for arm in ARMS:
            raw = read_lines(folder/f"{arm}.jsonl")
            location = folder/arm/"evaluation"
            rr = object_json(location/"outcomes.json")
            props = read_lines(location/"proxy_results.jsonl")
            assert len(raw) == len(rr) == len(props) == len(block["requests"])
            clean = []
            for request, g, r, p in zip(block["requests"], raw, rr, props, strict=True):
                assert g["sample_id"] == r["sample_id"] == p["sample_id"]
                assert g["token_ids"] == r["token_ids"] and len(g["token_ids"]) == PLAN["horizon"]
                assert request["condition"] == g["condition"] and request["target_system"] == g["target_system"]
                assert g["candidate_id"] == request["candidate_id"] and g["rng_seed"] == block["rng"]
                cov = None
                if r["parse_ok"]:
                    _,_,nodes,_,idx = parse(r["slices"].split())
                    cov = len(idx)/len(nodes)
                item = dict(sample_id=g["sample_id"],task=block["task"],arm=arm,train_seed=block["train_seed"],
                            rng_seed=block["rng"],block=name,candidate_id=g["candidate_id"],condition=g["condition"],
                            target_system=g["target_system"],checkpoint_sha=g["checkpoint_sha"],
                            coverage=cov==1,coverage_fraction=cov,parse=r["parse_ok"],syntax=r["syntax_valid"],
                            graph=r["native_graph_ok"],reasonable=r["reasonable"],reconstruct=r["full_reconstruction"],
                            converged=r["relax_converged"] is True,hit=p["hit"],raw_hit=p.get("property_window_hit",False),
                            proxy_status=p["status"],proxy_values=p["values"],proxy_errors=p["errors"],
                            absolute_errors=p.get("absolute_errors",{}),native_recon_status=r["status"],recon_error=r.get("error"),
                            recon_wall_s=r["wall_s"],proxy_wall_s=p["wall_s"],
                            sequence_tokens=g["content_tokens"],eos=g["first_eos"],valid_envelope=g["valid_envelope"],
                            dead=g["dead_step"] is not None,masked_steps=g["masked_steps"],
                            changed_top=g["changed_top_choice"],eos_rejected_steps=len(g["eos_rejected_steps"]),
                            raw_argmax_element_at_cap_steps=g["raw_argmax_element_at_cap_steps"],
                            generated_more_than_20=g["first_unaddressable_node"],n_nodes=g["n_nodes"],
                            normalized_edge_duplicates=g["duplicates"],elements=r.get("elements",[]),
                            composition=r.get("composition"),structure_file=str((location/r["structure_json"]).relative_to(ROOT)) if r.get("structure_json") else None)
                clean.append(item)
            records[arm][name] = clean
    flat = [r for arm in ARMS for block in PLAN["blocks"] for r in records[arm][block["id"]]]
    assert len(flat) == len({r["sample_id"] for r in flat}) == 1800
    return records, timings, flat


def standardize(s):
    return s.get_reduced_structure(reduction_algo="niggli").get_sorted_structure()


def structures(records, flat):
    matcher = StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True)
    train = defaultdict(list)
    cifs = object_json(P14/"data/raw/cifs_filtered.json")
    with (P14/"data/metadata/structure_groups.csv").open() as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                s = standardize(Structure.from_str(cifs[int(r["source_cif_index"])]["cif"],fmt="cif"))
                train[s.composition.reduced_formula].append(s)

    def representative(comp, row, struct, groups):
        choices = groups[comp]
        for key, reference in choices:
            if matcher.fit(struct,reference):
                return key
        choices.append((row["sample_id"],struct))
        return row["sample_id"]

    for arm in ARMS:
        all_groups = defaultdict(list)
        reasonable_groups = defaultdict(list)
        for row in itertools.chain.from_iterable(records[arm].values()):
            if not row["reconstruct"]:
                continue
            s = standardize(Structure.from_dict(object_json(ROOT/row["structure_file"])))
            formula = s.composition.reduced_formula
            try:
                row["realized_system"] = SpacegroupAnalyzer(s,symprec=.01,angle_tolerance=5).get_crystal_system()
            except Exception as exc:
                row["realized_system"] = "unknown"
                row["symmetry_error"] = repr(exc)
            row["rep_3d"] = representative(formula,row,s,all_groups)
            if row["reasonable"]:
                row["rep_reasonable"] = representative(formula,row,s,reasonable_groups)
                row["novel_to_train"] = not any(matcher.fit(s,t) for t in train[formula])
    write_csv("data/P16逐样本结果.csv",flat)


def mean(values):
    return statistics.mean(values) if values else None


def ratio(a,b):
    return a/b if b else None


def div(rows):
    if len(rows) < 2:
        return None
    elements = Counter(frozenset(r["elements"]) for r in rows)
    numerator = 0.
    for (a, an), (b, bn) in itertools.combinations(elements.items(), 2):
        numerator += (1-len(a&b)/len(a|b))*an*bn
    return numerator/math.comb(len(rows),2)


def summarize(rows, blocks, timings, arm, scope, key):
    n = len(rows)
    eligible = [r for r in rows if r["reasonable"]]
    end = [r for r in rows if r["reconstruct"]]
    n3d, good = len(end), len(eligible)
    generation = sum(timings[x["id"]]["seconds"][arm] for x in blocks)
    recon = sum(r["recon_wall_s"] for r in rows)
    prop_s = sum(r["proxy_wall_s"] for r in rows)
    unique = len({r["rep_reasonable"] for r in eligible})
    result = dict(scope=scope,key=key,arm=arm,n=n,reasonable=good,reconstruct=n3d,unique_reasonable=unique,
                  unique_after_recon=len({r["rep_3d"] for r in end}),
                  novel_unique=len({r["rep_reasonable"] for r in eligible if r["novel_to_train"]}),
                  all_compositions=dict(Counter(r["composition"] for r in eligible)),
                  observed_prefix_size_distribution=dict(Counter(str(r["n_nodes"]) for r in rows)),
                  reasonable_prefix_size_distribution=dict(Counter(str(r["n_nodes"]) for r in eligible)),
                  realized_crystal_system=dict(Counter(r["realized_system"] for r in eligible)),
                  target_crystal_system_all=dict(Counter(r["target_system"] for r in rows)),
                  realized_matches_target=sum(r["target_system"]==r["realized_system"] for r in eligible),
                  failure_status=dict(Counter(r["native_recon_status"] for r in rows)),
                  proxy_failures=sum(r["proxy_status"]=="PROXY_FAILURE" for r in rows),
                  diversity_jaccard_good=div(eligible),diversity_jaccard_3d=div(end),
                  length_mean=mean([r["sequence_tokens"] for r in rows]),
                  length_median=statistics.median([r["sequence_tokens"] for r in rows]),
                  length_p95=float(np.quantile([r["sequence_tokens"] for r in rows],.95)),
                  prefix_node_median=statistics.median(r["n_nodes"] for r in rows),
                  reasonable_node_median=statistics.median(r["n_nodes"] for r in eligible) if eligible else None,
                  no_eos=sum(r["eos"] is None for r in rows),dead=sum(r["dead"] for r in rows),
                  masks=sum(r["masked_steps"]>0 for r in rows),changed_argmax=sum(r["changed_top"]>0 for r in rows),
                  eos_masked=sum(r["eos_rejected_steps"]>0 for r in rows),
                  above_20=sum(r["generated_more_than_20"] for r in rows),
                  raw_argmax_at_cap=sum(r["raw_argmax_element_at_cap_steps"]>0 for r in rows),
                  gpu_infer_s=generation,cpu_recon_service_s=recon,cpu_proxy_service_s=prop_s,
                  peak_allocated_bytes=max(timings[x["id"]]["peak_allocated_bytes"][arm] for x in blocks),
                  physical_ar_forwards=PLAN["horizon"]*len(blocks),request_steps=PLAN["horizon"]*n,
                  reasonable_per_gpu_min=ratio(60*good,generation),
                  unique_per_gpu_min=ratio(60*unique,generation),
                  reasonable_per_service_min=ratio(60*good,generation+recon),
                  unique_per_service_min=ratio(60*unique,generation+recon),
                  unique_per_service_min_incl_proxies=ratio(60*unique,generation+recon+prop_s))
    eos=[r["eos"] for r in rows if r["eos"] is not None]
    result.update(eos_mean=mean(eos),eos_median=statistics.median(eos) if eos else None)
    for metric in (*METRICS,"syntax","converged","raw_hit"):
        count = sum(r[metric] for r in rows)
        result[metric] = count
        result[metric+"_pct_all"] = 100*count/n
        result[metric+"_n_3d"] = sum(r[metric] for r in end)
        result[metric+"_pct_3d"] = ratio(100*result[metric+"_n_3d"],n3d)
    for k, label in PROPS.items():
        for key2,subset in (("reasonable",eligible),("3d",end)):
            values=[r["absolute_errors"][k] for r in subset if k in r["absolute_errors"]]
            result[f"{label}_mae_{key2}"] = mean(values)
            result[f"{label}_mae_{key2}_predictions"] = len(values)
    return result


def scopes():
    yield "pooled","all",PLAN["blocks"]
    for task in TASKS:
        yield "task",task,[x for x in PLAN["blocks"] if x["task"]==task]
    for seed in TRAINS:
        yield "train_seed",str(seed),[x for x in PLAN["blocks"] if x["train_seed"]==seed]
    for task in TASKS:
        for seed in TRAINS:
            yield "checkpoint",f"{task}:{seed}",[x for x in PLAN["blocks"] if x["task"]==task and x["train_seed"]==seed]


def analyze(records,timings):
    rollup = {}
    for scope,key,blocks in scopes():
        for arm in ARMS:
            rows = [r for block in blocks for r in records[arm][block["id"]]]
            rollup[scope,key,arm]=summarize(rows,blocks,timings,arm,scope,key)
    for block in PLAN["blocks"]:
        for arm in ARMS:
            key = block["id"]
            rollup["sampling_seed",key,arm]=summarize(records[arm][key],[block],timings,arm,"sampling_seed",key)
    write_csv("reports/P16_experiment_summary.csv",list(rollup.values()))
    return rollup


def paired(records):
    rng=np.random.default_rng(PLAN["statistics_rng"])
    summaries={}
    for scope,key,blocks in scopes():
        by_stratum=defaultdict(list)
        for b in blocks:
            by_stratum[b["task"],b["train_seed"]].append(b["id"])
        plan=[(ids,rng.integers(0,len(ids),(PLAN["bootstrap"],len(ids)))) for ids in by_stratum.values()]
        n=sum(b["count"] for b in blocks)
        totals={b["id"]:b["count"] for b in blocks}
        for a,b in BASELINES:
            for metric in METRICS:
                delta={x["id"]:sum(int(u[metric])-int(v[metric]) for u,v in
                                   zip(records[a][x["id"]],records[b][x["id"]],strict=True)) for x in blocks}
                nums=sum(np.array([delta[x] for x in ids])[indices].sum(axis=1) for ids,indices in plan)
                den=sum(np.array([totals[x] for x in ids])[indices].sum(axis=1) for ids,indices in plan)
                lo,hi=np.quantile(nums*100/den,[.025,.975])
                summaries[scope,key,a,b,metric]=dict(scope=scope,key=key,arm=a,baseline=b,metric=metric,n=n,
                                                     pp=100*sum(delta.values())/n,lo=float(lo),hi=float(hi))
    write_csv("data/P16_paired_bootstrap.csv",list(summaries.values()))
    return summaries


def js(a,b):
    a_s=sum(a.values())
    b_s=sum(b.values())
    if not a_s or not b_s:
        return None
    value=0.
    for key in a.keys() | b.keys():
        p=a.get(key,0)/a_s
        q=b.get(key,0)/b_s
        m=(p+q)/2
        value += (p*math.log2(p/m) if p else 0) + (q*math.log2(q/m) if q else 0)
    return value/2


def evaluate_gates(rollup,effects):
    def row(arm):
        return rollup["pooled","all",arm]
    def effect(a,b):
        return effects["pooled","all",a,b,"reasonable"]
    thresholds=PLAN["thresholds"]
    baseline, c2, c3 = map(row,("C0","C2","C3"))
    ratio_unique=ratio(c2["unique_per_service_min"],baseline["unique_per_service_min"])
    composition_ratio=ratio(c2["diversity_jaccard_good"],baseline["diversity_jaccard_good"])
    delta_js=js(baseline["realized_crystal_system"],c2["realized_crystal_system"])
    peer=object_json(ROOT/"data/independent_reconstruction.json")
    matched=[x["match"] for x in peer if x.get("match") is not None]
    discrepancies=sum(x.get("geometry_same") is False for x in peer)
    replay_ok=bool(matched and sum(matched)/len(matched)>=thresholds["replay_match_min"] and
                   discrepancies<=thresholds["geometry_disagreements_max"])
    per_seed={str(seed):effects["train_seed",str(seed),"C2","C0","reasonable"]["pp"] for seed in TRAINS}
    per_task={task:effects["task",task,"C2","C0","reasonable"]["pp"] for task in TASKS}
    checks=dict(all_train_seeds=all(v>0 for v in per_seed.values()),paired_ci=effect("C2","C0")["lo"]>0,
                no_task_reversal=all(v>=thresholds["task_reversal_pp"] for v in per_task.values()),
                diversity=composition_ratio is not None and composition_ratio>=thresholds["composition_ratio"] and
                          delta_js is not None and delta_js<=thresholds["crystal_system_js_max"],
                unique_throughput=ratio_unique is not None and ratio_unique>=thresholds["normalized_unique_throughput_ratio"],
                independent_reconstruction=replay_ok)
    strict=dict(paired_ci=effect("C3","C2")["lo"]>0,unique_throughput=c3["unique_per_service_min"]>=c2["unique_per_service_min"])
    decision=dict(C2="PASS" if all(checks.values()) else "INCONCLUSIVE",C3="PASS" if all(strict.values()) else "RETAIN_C2_POLICY",
                  C2_checks=checks,C3_checks=strict,per_seed_pp=per_seed,per_task_pp=per_task,
                  composition_jaccard_ratio=composition_ratio,crystal_system_js_bits=delta_js,
                  unique_throughput_ratio=ratio_unique,independent_selected=len(peer),independent_matched=sum(matched),
                  independent_matchable=len(matched),independent_geometry_disagreements=discrepancies,
                  composition_js_bits=js(baseline["all_compositions"],c2["all_compositions"]))
    write_json("data/decision.json",decision)
    return decision


def run():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=UserWarning,module="pymatgen")
        records,timings,flat=collect()
        structures(records,flat)
    rollup=analyze(records,timings)
    effects=paired(records)
    decision=evaluate_gates(rollup,effects)
    write_json("data/results.json",{
        "pooled":[rollup["pooled","all",a] for a in ARMS],
        "scoped":[r for (scope,_,_),r in rollup.items() if scope!="sampling_seed"],
        "effects":[e for e in effects.values()],"decision":decision})
    print(json.dumps(decision,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    run()
