import os
from collections import defaultdict
import numpy as np
from common108 import *

out=[]
def add(path,purpose,expected=None,limit=""):
    path=Path(path)
    digest_value=sha(path)
    if expected is not None and digest_value!=expected:
        raise ValueError(f"Historical seal mismatch {path}")
    out.append(dict(path=str(path.relative_to(PROJECT)),sha256=digest_value,expected_sha256=expected,
                    size_bytes=path.stat().st_size,purpose=purpose,limit=limit))
    return digest_value

def main():
    p=stage(107)
    for r in rows(p/"manifests/P107_scheduler_manifest.csv"):
        add(r["path"],"frozen scheduler or upstream C2 source",r["sha256"])
    for file in ("decision_result.json","P107_scheduler_manifest.csv","P107_request_manifest.csv","execution_plan.json",
                 "P107_checkpoint_manifest.csv","historical_input_hashes.csv","gpu_ledger.json","structural_result.json","cpu_gate.json"):
        add(p/"manifests"/file,"P107 provenance")
    for f in ("P107_final_decision.md","P107_throughput_analysis.md","P107_latency_analysis.md","P107_scheduler_correctness.md",
              "P107_c2_semantic_equivalence.md","P107_compute_efficiency.md","P107_scheduler_comparison.csv","P107_output_equivalence.csv"):
        add(p/"reports"/f,"P107 frozen verdict / performance")
    one,=rows(p/"manifests/P107_checkpoint_manifest.csv")
    ck,vocab=Path(one["checkpoint"]),Path(one["vocabulary"])
    c2=EXP/"P30_constrained_curriculum/src/mask30.py"
    config=stage(104)/"manifests/training_contract.json"
    add(ck,"P107 checkpoint MLE",one["sha256"])
    add(vocab,"tokenizer",one["vocabulary_sha256"])
    for seed in (9301,9302,9303):
        lock=stage(93)/f"runs/{seed}/test/configs/cases.json"
        r=read(lock)["K2-u2000"]
        add(lock,f"seed {seed} K2 checkpoint lock")
        add(r["path"],f"K2 checkpoint seed {seed} step {r['step']}",r["sha256"])
    config_sha=add(config,"P104 source, D20000, update and exposure lock")
    for n,files,purpose,limit in [
        (106,("P106_top3_experiment_designs.md","P106_candidate_ranking.md","P106_algorithm_candidate_catalog.md",
              "P106_mattergpt_bottleneck_analysis.md","P106_candidate_feasibility.md","P106_final_decision.md"),"C11 original","concept only"),
        (64,("P64_probability_distribution_shift.md",),"fixed-prefix temporal shift","aggregate metrics"),
        (77,("P77_distribution_and_layer_analysis.md","P77_final_decision.md"),"fixed-prefix temporal shift","per-position scalars archive, unused forward logits"),
        (78,("P78_final_decision.md","P78_training_efficiency.md"),"ordinary early stop comparator","different checkpoint evaluation"),
        (97,("P97_condition_swap.csv",),"condition sensitivity","aggregates, no full logits"),
        (99,("P99_final_decision.md","P99_offline_artifact_inventory.csv"),"legal endpoint audit","partial scores/ranks"),
        (101,("P101_final_decision.md","P101_per_request_results.csv"),"NIAM rollout identity","endpoints, no next-token vectors"),
        (103,("P103_rollout_error_summary.csv","P103_equivalent_dataset_audit.md"),"equivalence support and rollouts","historical replay signals"),
        (104,("P104_final_decision.md","P104_compute_efficiency.md"),"REVA and generation","whole-sequence per-view scores"),
        (105,("P105_view_probability_manifest.csv","P105_final_decision.md"),"ECML views","whole-sequence probabilities"),
    ]:
        for f in files:add(stage(n)/"reports"/f,purpose,limit=limit)
    add(stage(64)/"metrics/prefix_distribution.json","P64 temporal KL")
    for f in sorted((stage(77)/"mechanism").glob("position_*.npz")):
        add(f,"P77 per-position scalar diagnostics",limit="no categorical vectors")
    for f in ("replay_receipt.json","request_manifest.jsonl.gz"):
        add(stage(38)/"data"/f,"P38 exact source replay / request identity")
    for r in rows(M/"P108_group_source_sha256.csv"):
        f=PROJECT/r["path"]
        if all(v["path"]!=str(f.relative_to(PROJECT)) for v in out):add(f,"exact grouping input",r["sha256"])
    emit(M/"P108_historical_manifest.csv",out)
    files=dict(checkpoint=ck,vocabulary=vocab,c2=c2,training=config)
    save(HERE/"inference/scheduler_config.json",dict(
         files={k:os.path.relpath(v,HERE) for k,v in files.items()},
         service=dict(scheduler="B2",checkpoint_sha256=one["sha256"],vocabulary_sha256=one["vocabulary_sha256"],
                      c2_source_sha256=sha(c2),precision="float32"),training_contract_sha256=config_sha,
         frozen_policy=dict(width=20,window=415,temperature=.9,top_k=50,top_p=.9)))
    census=rows(R/"P108_group_dispersion.csv")
    memberships=rows(M/"P108_prefix_group_manifest.csv")
    structures={r["group_id"]:r["structure_id"] for r in memberships if r["panel"]=="P104"}
    by=defaultdict(lambda:defaultdict(lambda:np.zeros(3,dtype=int)))
    for r in census:
        if r["panel"]!="P104":continue
        by[(r["type"],r["split"])][structures[r["group_id"]]]+=np.array(
            [1,int(r["label_token_variants"])>1,int(r["next_event_variants"])>1])
    rng=np.random.default_rng(1082026)
    metrics=[]
    for (kind,split),d in sorted(by.items()):
        vals=np.array(list(d.values()))
        rep=vals[rng.integers(0,len(vals),size=(5000,len(vals)))].sum(1)
        t=vals.sum(0)
        for i,m in enumerate(("any_next_token_disagreement","any_next_complete_event_disagreement"),1):
            lo,hi=np.quantile(rep[:,i]/rep[:,0],[.025,.975])
            metrics.append(dict(type=kind,split=split,structures=len(vals),groups=int(t[0]),disagree=int(t[i]),
                                rate=t[i]/t[0],lo=lo,hi=hi,resamples=5000,rng=1082026))
    emit(R/"P108_next_label_disagreement.csv",metrics)

if __name__=="__main__":main()
