"""Run P58 evidence extraction and limited offline replays. No generation backend."""
import csv
import gzip
import json
import os
import platform
import socket
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import numpy as np
import scipy
import sklearn

import read_history as history
from replay import (Candidate, Outcome, compare, distributions, feedback_tests, group_fit,
                    p39_fit, p39_universe, p46_universe, planned_pairs, metrics_for)

H=history.HERE
E=history.EXP
TOUCH={
"P28_fudge_mbr": ("reports/P28_decision.md","src/finish28.py","src/fudge28.py","src/mbr28.py","data/locked_candidate_pool.json","data/candidate_pool_summary.json"),
"P30_constrained_curriculum": ("reports/P30_decision.md","src/mask30.py","src/sample30.py","data/A_statistics.json"),
"P30_constrained_decoding": ("README.md","data/gpu_parity_timing.csv","data/worker_sweep_trace.json",
                             "runs/C0/outcomes.json","runs/C2/outcomes.json"),
"P31_dpp_dpo": ("reports/P31_decision.md","src/select31.py","data/pool_manifest.json","data/dpp_summary.json"),
"P32_mrt_graph_dbs": ("reports/P32_decision.md","src/dbs32.py","src/risk32.py","src/graph_gate32.py",
                     "data/mrt_candidate_manifest.csv","data/standard_dbs_trace_g1.json","runs/pool/outcomes.json"),
"P33_exact_speculative_decoding": ("reports/P33_decision.md","src/cache33.py","src/pilot33.py","data/gpu_batch_metrics.csv","data/trace_audit.json"),
"P34_mapelites_grpo": ("reports/P34_decision.md","src/archive34.py","src/map_pilot34.py","data/historical_reward_summary.json","data/actual_multiview_pairs.json"),
"P38_token_level_diversity_attribution": ("reports/P38_decision.md","src/intervention38.py","src/geometry38.py","data/request_manifest.jsonl.gz","data/intervention_gpu_progress.json"),
"P39_eos_boundary_branching": ("reports/P39_decision.md","src/analyze39.py","src/generate39.py","src/core39.py"),
"P46_mtp_k2_replication": ("reports/P46_decision.md","src/sample46.py","src/supervised_pipeline46.py","data/design_manifest.json"),
"P55_constraint_triggered_mtp": ("reports/P55_decision.md","src/masks55.py","src/metrics55.py"),
"P56_innovation_discovery": ("README.md","reports/P56_adaptive_search_candidates.md","reports/P56_adaptive_search_novelty_audit.md","historical_audit/stages.tsv"),
"P57_grammar_addressed_ssm_memory": ("reports/P57A_architecture_implementation.md","P57B/reports/P57B_decision.md",
                       "P57B/reports/P57B_inference_efficiency.md","P57B/data/trained_timing.json","P57B/data/cpu_recon_receipt.json"),
}


def track_sources():
    checks=[]
    for stage, paths in TOUCH.items():
        for rel in paths:
            p=E/stage/rel
            if p.is_file():
                history.track(p)
            checks.append(dict(stage=stage,path=rel,exists=p.is_file()))
    history.csv_out("manifests/coverage_sources.csv",checks)
    indexed={}
    for stage,patterns in {
       "P28_fudge_mbr":("data/*pool*","data/*/raw.json","data/*/outcomes.json"),
       "P30_constrained_curriculum":("runs/*/raw.json","runs/*/outcomes.json","data/*statistics*"),
       "P30_constrained_decoding":("runs/*/raw.json","runs/*/outcomes.json"),
       "P31_dpp_dpo":("data/*pool*","data/*selection*"),
       "P32_mrt_graph_dbs":("data/*trace*","runs/pool/*.json"),
       "P33_exact_speculative_decoding":("runs/endpoint/*/*.csv","data/*metrics*","data/*trace*"),
       "P34_mapelites_grpo":("runs/*/*/*.json","data/*pool*","data/*multiview*"),
       "P38_token_level_diversity_attribution":("runs/replay/*/*.npz","runs/intervention/*/raw.json"),
       "P39_eos_boundary_branching":("runs/pilot_v1_s42/*receipt*.json","data/*per_endpoint*"),
       "P57_grammar_addressed_ssm_memory":("P57B/runs/*/*/raw.json","P57B/runs/*/*/timing.json","P57B/data/retrieval_diagnostics.json")
    }.items():
        base=E/stage
        indexed[stage]={pat:[str(p.relative_to(E)) for p in sorted(base.glob(pat)) if p.is_file()] for pat in patterns}
    history.json_out("manifests/support_file_inventory.json",indexed)


def historical_cells(out,pick,cells):
    rows=[]
    for dec in ("C0","C2"):
        for seed in history.SEEDS:
            u,_=p46_universe(cells[seed,dec])
            for frac,curves in out[dec]["cells"][str(seed)]["curves"].items():
                selections=pick[f"{dec}|{seed}|{frac}"]
                for pol,data in curves.items():
                    reread=metrics_for(selections[pol],u)
                    for key,other in (("unique","unique"),("novel","novel_unique"),("reasonable","reasonable")):
                        assert reread[key]==data[other], (dec,seed,frac,pol,key)
                    rows.append(dict(dataset="P56_reverified_fixed_pool",decoder=dec,seed=seed,cost="cpu_worker_service_s",
                        budget_fraction=float(frac),policy=pol,completed=data["launched"],unique=data["unique"],
                        reasonable=data["reasonable"],novel=data["novel_unique"],geometry=data["geometry"],
                        geometry_n=data["geometry_support"],proxy_n=data["proxy_n"],proxy_mae=data["proxy_abs_error"],
                        spent=data["cpu_service_s"],budget=float(frac)*out[dec]["cells"][str(seed)]["CPU_worker_sum"],
                        representatives=data["representatives"]))
    return rows


def main():
    if socket.gethostname().split(".")[0]!="compute-2" or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("Pinned CPU execution environment not available")
    start=time.monotonic()
    track_sources()
    history.track(E/"P45_advanced_sequence_architecture/src/eval45.py")
    cells,p46_manifest,p46_support,costs=history.p46()
    print("P46/P55 aligned",len(p46_manifest),flush=True)
    p38,p38_roles,p38_receipt=history.p38()
    print("P38 checked",len(p38),flush=True)
    p39,b1,all39,profile39,split39,blocks39,cpu39=history.p39()
    print("P39 checked",len(p39),len(all39),flush=True)
    out,pick=history.historical_policy()
    archive=historical_cells(out,pick,cells)
    print("P56 policy yields reverified",len(archive),flush=True)
    shutil.copyfile(history.track(history.P56/"src/adaptive.py"),H/"src/P56_adaptive_frozen.py")
    history.json_out("data/p56_reference.json",{dec:{k:out[dec][k] for k in ("primary_vs_baselines","AUC_simple","AUC_rich")}
                                               for dec in ("C0","C2")})
    p39_hash={r["unit_id"]:r for r in p39}
    manifest=[]
    for r in all39:
        pr=p39_hash[r["unit_id"]]
        same=r["arm"] in ("B1","B2")
        manifest.append(dict(source="P39", unit_id=r["unit_id"], sample_id=r["sample_id"], seed=r["train_seed"],
             decoder="C2", arm=r["arm"], branch=r["branch"], condition=r["condition"], checkpoint=r["checkpoint"],
             weight_sha=r["weight_sha"], parent_request_id=r["parent_request_id"], crystal_group=None,
             prefix_id=r["prefix_id"], prefix_tokens=pr["ids"] if same else [], parser_state=pr["state"] if same else None,
             state_sha=pr["state_sha"] if same else None, top_filtered_support=pr["c2_support"] if same else None,
             raw_original_entropy=None, removed_mass=None, sample_seed=r.get("sampling_rng_seed"),
             block=r["block"], prefix_length=len(pr["ids"]) if same else 0,
             outcome_archive=f"P39_eos_boundary_branching/runs/pilot_v1_s42/{r['arm']}/{r['block']}/outcomes.json",
             structure_evidence_dir=r.get("evidence_dir"), observed_token_ids=r["token_ids"][:r["generated_positions"]],
             decision_positions=r["observed_suffix_positions"], candidate_gpu_active_s=None, prefill_gpu_s=None,
             suffix_gpu_s=None, parser_s=None, cache_snapshot_s=None, cache_restore_s=None, matching_s=None,
             worker_cpu_s=r.get("worker_cpu_s"), stage_wall=r.get("stage_wall"), reasonable=r["reasonable"],
             reconstructed=r["full_reconstruction"], structure_class=r["class_id"], novel=r["novel"],
             status=r["status"], structure_json=r.get("structure_json"), eform_proxy=r.get("eform_proxy"),
             partition=split39[r["unit_id"]], history_counts_kind="not logged online"))
    split46, estimates, prediction, models=group_fit(cells)
    for row in p46_manifest:
        row["partition"]=split46[row["crystal_group"]]
    with gzip.open(H/"data/observed_trace_manifest.jsonl.gz","wt",encoding="utf-8") as f:
        for r in [*p46_manifest,*manifest]:
            f.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
    history.csv_out("data/p46_exact_prefix_coverage.csv",p46_support)
    history.json_out("data/p46_cost_attribution.json",costs)
    history.json_out("data/p39_cost_attribution.json",{"gpu_batch_logs":blocks39,"cpu_batches":cpu39})
    history.json_out("data/p38_forced_action_support.json",{"rows":p38,"roles":p38_roles,"historical_gpu_receipt":p38_receipt})
    history.json_out("data/splits.json",{"P46_crystal_groups":split46,"P39_frozen_parent_groups":split39})
    stats=[]
    replays=[]
    feedback={}
    rng=np.random.default_rng(58025)
    for seed in history.SEEDS:
        for dec in ("C0","C2"):
            box=cells[seed,dec]
            u,hidden=p46_universe(box)
            pool=defaultdict(list)
            for i,g in enumerate(u["groups"]):
                if split46[g]=="test":
                    pool[g].append(Candidate(i,g,*map(float,estimates[seed,dec][i])))
            rows=compare(pool,hidden,u,"P46_heldout_fixed_cpu_queue",seed,dec,"cpu_worker_service_s")
            stats.extend(distributions(u,planned_pairs(rows,pool),rng))
            feedback[f"P46:{seed}:{dec}"]=feedback_tests(box["rows"],u,{g:[c.ident for c in q] for g,q in pool.items()})
            replays.extend(rows)
    rows39,est39,metrics39,models39=p39_fit(p39,b1,split39)
    u=p39_universe(rows39,profile39)
    for kind,(p,c,clipped) in est39.items():
        pool=defaultdict(list)
        hidden={}
        for i,r in enumerate(rows39):
            g=r["unit_id"]
            if split39[g]=="test":
                pool[g].append(Candidate(i,g,*map(float,p[i])))
            hidden[i]=Outcome(float(c[i]),r["reasonable"],frozenset([("class",r["class_id"])]))
        rows=compare(pool,hidden,u,"P39_heldout_native_draws",42,"C2",kind)
        stats.extend(distributions(u,planned_pairs(rows,pool),rng))
        replays.extend(rows)
    feedback["P39:B1:C2"]=feedback_tests(rows39,u,{g:[c.ident for c in q] for g,q in pool.items()})
    feedback["P39:B1:all_prefix_descriptive"]=feedback_tests(rows39,u,dict((r["unit_id"],[i,i+1]) for i,r in enumerate(rows39) if i%2==0))
    coverage=dict(P46_trace_n=len(p46_manifest), P46_candidate_gpu_active_time_n=0,
        P46_worker_cpu_records=sum(r["worker_cpu_s"] is not None for r in p46_manifest),
        P46_reconstructed=sum(r["reconstructed"] for r in p46_manifest),
        P46_eligible=sum(r["eligible"] for r in p46_manifest), P46_unique_flags=sum(r["frozen_unique"] for r in p46_manifest),
        P46_state_64_live=sum(r["parser"]["active"] for r in p46_manifest),
        P39_trace_n=len(all39),P39_resume_prefix_n=len(p39),P39_native_draws=sum(map(len,b1.values())),
        P39_native_prefixes_three_plus=0,P39_candidate_gpu_active_time_n=0,
        P39_native_worker_cpu_records=sum(r["worker_cpu_s"] is not None for r in manifest if r["arm"]=="B1"),
        P39_native_reconstructed=sum(r["reconstructed"] for r in manifest if r["arm"]=="B1"),
        P39_native_reasonable=sum(r["reasonable"] for r in manifest if r["arm"]=="B1"),
        P39_native_class_n=len({r["structure_class"] for r in manifest if r["arm"]=="B1" and r["reasonable"]}),
        P39_native_positive_unique_by_prefix=Counter(feedback["P39:B1:all_prefix_descriptive"]["unique_by_group"].values()),
        P39_distinct_native_suffixes=sum(tuple(v[0]["token_ids"][:v[0]["generated_positions"]])!=tuple(v[1]["token_ids"][:v[1]["generated_positions"]]) for v in b1.values()),
        P39_test_native_zero_position_charge=est39["conditional_suffix_positions"][2],
        P39_block_cost=numbers39(blocks39),
        P38_observations=len(p38),P38_forced_prefixes=len(p38_roles),
        P38_natural_sampling_actions=0,P38_role_totals=Counter(r["action_role"] for r in p38),
        reference_gpu_primary="NOT_IDENTIFIED")
    history.json_out("data/coverage.json",coverage)
    history.json_out("data/feedback_transitions.json",feedback)
    history.json_out("data/predictors.json",{"P46":models,"P39":models39})
    history.json_out("data/prediction_metrics.json",{"P46":prediction,"P39":metrics39})
    history.json_out("data/replays.json",archive+replays)
    history.csv_out("reports/P58_budget_replay_statistics.csv",
                     [{k:v for k,v in row.items() if not isinstance(v,list)} for row in archive+replays])
    history.csv_out("data/group_bootstrap_diagnostics.csv",stats)
    history.csv_out("data/main_comparisons.csv",[dict(decoder=d,budget_fraction=.5,policy=a,baseline=b,
        gpu_active_budget="NA",effect="NA",ci="NA",holm_p="NA",state="NOT_IDENTIFIED")
        for d in ("C2","C0") for a,b in (("B5","B3"),("B6","B3"),("B5","B4"))])
    history.preserve_manifest()
    history.json_out("logs/cpu_execution.json",dict(host=socket.gethostname(),python=sys.version.split()[0],
            numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,platform=platform.platform(),
            visible_cuda=os.environ["CUDA_VISIBLE_DEVICES"],gpu_hours=0.0,seconds=time.monotonic()-start,
            n_main_comparable=0, diagnostic_policy_rows=len(replays),P56_rows_reverified=len(archive),boot_rows=len(stats)))
    print("CPU analysis complete",len(replays),len(stats),flush=True)


def numbers39(blocks):
    fields={}
    for arm in sorted({r["arm"] for r in blocks}):
        rows=[r for r in blocks if r["arm"]==arm]
        fields[arm]={k:sum(x.get(k,0) for x in rows) for k in ("seconds","parser_s","shared_prefill_seconds","forwards","row_tokens","generated_tokens")}
        fields[arm]["n_batches"]=len(rows)
    return fields


if __name__=="__main__":
    main()
