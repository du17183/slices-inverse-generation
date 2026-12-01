"""Verify the exact candidates' source, weights, configuration, and archived labels."""
import inspect
import json
from collections import Counter

import numpy as np
from benchmark import p16
from mask30 import Masks, Prefix

from core114 import *


def bind(di, entries, receipt):
    archive = archived_hashes(di)
    for s in entries:
        require_hash(di/s,archive[s])
        receipt[str(di/s)] = archive[s]


def main():
    assert read(P113/"manifests/delivery_verification.json")["status"] == "PASS"
    p113_items=["README.md", "manifests/experiment_lock.json", "manifests/checkpoint_audit.csv",
                "manifests/protocol.md", "manifests/test_targets.json", "manifests/test_lease.json",
                "manifests/test_completed_lease.json", "manifests/test_continuation_lease.json", "manifests/pilot_lease.json",
                "manifests/delivery_verification.json", "manifests/historical_initialization_check.json", "src/generate113.py",
                "src/stats113.py", "src/select113.py", "src/runtime.sh", "reports/P113_Checkpoint_Audit.md",
                "reports/P113_Candidate_Pool_Analysis.md","reports/P113_Quality_Analysis.md","reports/P113_Diversity_Analysis.md",
                "reports/P113_Factorial_Interaction_Analysis.md","reports/P113_Compute_Cost_Analysis.md",
                *[f"data/test/{f}" for f in ("generated.json","generation_receipt.json","pools.json",
                                            "eight_group_selection.json","eight_cell_summary.csv","eight_cell_by_training_seed.csv",
                                            "pool_paired_effects.csv","paired_effects.csv","fingerprints.npz","metric_receipt.json",
                                            "evaluation/work/endpoint_records.json","evaluation/work/geometry_receipt.json",
                                            "evaluation/work/alignn/receipt.json","evaluation/work/p0/receipt.json",
                                            "cost_receipt.json","selection_timing.json","teacher_diagnostics.csv")]]
    for seed in SEEDS:
        for arm in ARMS:
            p113_items += [f"data/test/{seed}_{arm}_teacher.{ext}" for ext in ("json","npz")]
    digest={}
    bind(P113,p113_items,digest)
    l=locked()
    g=read(TEST/"generation_receipt.json")
    assert g["status"]=="PASS" and g["requests"]==9984 and g["tapes"]==2496
    assert {(x["training_seed"],x["method"]) for x in l["models"]}=={(s,a) for s in SEEDS for a in ARMS}
    assert len(l["models"])==len(g["timings"])==12
    p93hash=archived_hashes(P93)
    by_config=[]
    for model in l["models"]:
        assert model["step"]==2000
        p=Path(model["path"])
        assert p93hash[str(p.relative_to(P93))]==model["sha256"]
        require_hash(p,model["sha256"])
        digest[str(p)]=model["sha256"]
        timing=next(x for x in g["timings"] if x["model"]==model)
        assert timing["requests"]==832 and len(timing["chunks"])==4
        assert timing["chunks"][0]["parity"]["max_abs"]<=1e-4
        teacher=TEST/f"{model['training_seed']}_{model['method']}_teacher.npz"
        assert digest[str(teacher)]==timing["teacher"]["sha256"] and timing["teacher"]["n"]==104
        by_config.append(model|dict(frozen_c2=True,target_roster_sha256=l["rosters"]["test"],
                          candidates=timing["requests"], cache_maxabs=timing["chunks"][0]["parity"]["max_abs"]))
    emit(OUT/"checkpoint_verification.csv",by_config)
    for path,h in l["files"].items():
        require_hash(path,h)
        digest[path]=h
    config=l["config"]
    policy=dict(width=20,window=415,temperature=.9,top_k=50,top_p=.9)
    assert config["frozen_policy"]==policy
    assert config["service"]["scheduler"]=="B2" and config["service"]["precision"]=="float32"
    for role,key in (("c2","c2_source_sha256"),("vocabulary","vocabulary_sha256")):
        path=(P108/config["files"][role]).resolve()
        require_hash(path,config["service"][key])
        digest[str(path)]=config["service"][key]
    assert Path(inspect.getfile(Masks)).resolve()==(P108/config["files"]["c2"]).resolve()
    for obj in (Prefix.__base__,p16.p15.Grammar):
        path=Path(inspect.getfile(obj)).resolve()
        digest[str(path)]=sha(path)
    label_check=validate_native_training(l,p93hash,digest)
    for di,names in [
        (P93,["reports/P93_equal_budget_results.md","reports/P93_training_results.md",
              "reports/P93_experiment_summary.csv"]),
        (P83,["reports/P83_final_decision.md","reports/P83_protocol.md","reports/P83_experiment_summary.csv"])]:
        bind(di, names, digest)
    references=(
        "P48_mtp_auxiliary_task_optimization/reports/P48_gradient_conflict_diagnostics.md",
        "P46_mtp_k2_replication/reports/P46_decision.md",
        "P55_constraint_triggered_mtp/reports/P55_decision.md")
    for name in references:
        path=EXPERIMENTS/name
        digest[str(path)]=sha(path)
    save(MANIFESTS/"source_identities.json",dict(status="PASS",sha256=digest,
         p113_candidate_source_unchanged=True,formal_configs=config,logical_training_label_audit=label_check,
         frozen_vocabulary=str((P108/config["files"]["vocabulary"]).resolve()),
         c2_grammar_source=inspect.getfile(p16.p15.Grammar),c2_base_state_source=inspect.getfile(Prefix.__base__),
         new_gpu_hours=0, new_generation=0, new_training=0))
    print("Identity",len(by_config),"checkpoints;",len(digest),"sources;",len(label_check),"training seeds",flush=True)


def validate_native_training(lock,checksums,receipt):
    """Regenerate real t+1/t+2 label supports from the original 64,000 exposures per seed."""
    train_path=EXPERIMENTS/"P81_supervised_data_scaling/manifests/D20000_rows.json"
    ids=np.asarray([r["ids"] for r in read(train_path)],dtype=object)
    v=read((P108/lock["config"]["files"]["vocabulary"]).resolve())
    lengths=np.asarray([len(x)-1 for x in ids],dtype=int)
    assert len(lengths)==20000 and (lengths>1).all() and lengths.max()<=415
    assert all(x[0]==v[">"] and x[-1]==v["<"] and v["<"] not in x[:-1]
               and min(x)>=0 and max(x)<len(v) for x in ids)
    out=[]
    for seed in SEEDS:
        base=P93/f"runs/{seed}"
        terms=lock["training"][str(seed)]["identity"]
        require_hash(train_path,terms["D20000_sha256"])
        receipt[str(train_path)]=terms["D20000_sha256"]
        tape=base/f"manifests/D20000_seed{seed}_tape.npy"
        meta=base/"manifests/training_label_masks.json"
        masks=meta.with_suffix(".npz")
        require_hash(tape,terms["tape_sha256"])
        assert read(meta)["tape_sha256"]==terms["tape_sha256"]
        require_hash(masks,read(meta)["sha256"])
        for file in [meta,masks,tape,base/"configs/protocol.json",base/"manifests/input_identity.json"]:
            h=checksums[str(file.relative_to(P93))]
            require_hash(file,h)
            receipt[str(file)]=h
        pick=np.load(tape,allow_pickle=False)
        seq_lens=lengths[pick]
        assert pick.shape==(2000,32)
        with np.load(masks,allow_pickle=False) as z:
            arrays={k:z[k] for k in z.files}
        budgets={}
        for arm in ARMS:
            folder=base/"training"/arm
            for p in [folder/"updates.jsonl",folder/"done.json",folder/"step_2000.json"]:
                expected=checksums[str(p.relative_to(P93))]
                require_hash(p,expected)
                receipt[str(p)]=expected
            lines=[json.loads(row) for row in (folder/"updates.jsonl").read_text().splitlines()]
            assert len(lines)==2000 and [a["step"] for a in lines]==list(range(1,2001))
            assert [a["tape_index"] for a in lines]==list(range(2000))
            assert np.array_equal(seq_lens.sum(1),[a["main_tokens"] for a in lines])
            expected_aux=(seq_lens-1).sum(1) if "K2" in arm else np.zeros(2000,dtype=int)
            assert np.array_equal(expected_aux,[a["auxiliary_tokens"] for a in lines])
            for a in lines:
                assert np.isclose(a["total_loss"], .5*(a["main_loss"]+a["aux_loss"]) if a["aux_loss"] is not None
                                  else a["main_loss"], atol=1e-6, rtol=0)
            budgets[arm]=dict(updates=len(lines),main=int(seq_lens.sum()),aux=int(expected_aux.sum()),
                              last_update_clock_s=lines[-1]["complete_training_clock_s"],
                              isolated_head_gradient_cosines_available=any("gradient_cosine" in a for a in lines))
        assert np.array_equal(arrays["tape_indices"],pick)
        for horizon in (1,2):
            length=seq_lens+1-horizon
            assert np.array_equal(arrays[f"t{horizon}_length"],length)
            data=arrays[f"t{horizon}_mask"]
            expected=np.packbits(np.arange(416-horizon)[None,None,:]<length[...,None],axis=-1)
            assert np.array_equal(data,expected), (horizon,data.shape,expected.shape)
        out.append(dict(seed=seed,fold_data=terms,examples=pick.size,packbit_masks="PASS",
                        real_eos_h1=int(pick.size),real_eos_h2=int(pick.size),beyond_eos_supervised=0,budgets=budgets))
    save(OUT/"train_label_audit.json",out)
    return out


if __name__=="__main__":
    main()
