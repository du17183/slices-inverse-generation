"""Audit P46 inputs and materialize exact fixed sequences, never sampling."""
import json

import numpy as np

from common55 import (ARMS,DATA,DECODERS,EXP,HERE,P46,ROOT,SEEDS,sha,table,load,dump,cell,write_rows)
from data45 import get,START,START_SHA
from io27 import VOCAB,BOS,EOS,STOI,WINDOW
from readout28 import decode_completion

def sources():
    paths=[START,P46/"SHA256SUMS",P46/"config/plan.json",P46/"data/roster.json",P46/"data/design_manifest.json",
           P46/"data/validation_statistics.json",P46/"data/generation_statistics.json",P46/"data/decision.json",
           *sorted((P46/"src").glob("*.py")),
           EXP/"P27_pretrain_transfer/data_manifest/A_train.csv",EXP/"P27_pretrain_transfer/data_manifest/A_val.csv",
           EXP/"P27_pretrain_transfer/data_manifest/data_lock.json",ROOT/"data/splits/split_manifest_v2.json",
           ROOT/"p15_20261122/src/constraints.py",ROOT/"p15_20261122/src/infer.py",
           EXP/"P30_constrained_curriculum/src/mask30.py",EXP/"P30_constrained_curriculum/src/sample30.py",
           EXP/"P28_fudge_mbr/src/readout28.py",EXP/"P45_advanced_sequence_architecture/src/data45.py",
           EXP/"P45_advanced_sequence_architecture/src/mtp45.py",EXP/"P45_advanced_sequence_architecture/src/train45.py",
           ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py"]
    from common43 import splitpath
    paths.extend(splitpath(s) for s in ("A_train","A_val"))
    for i in (46,47,48,49,50,51,52,53,54):
        p=next(EXP.glob(f"P{i}_*"))
        paths.extend(p.glob("reports/*decision*.md"))
        paths.extend(p.glob("SHA256SUMS"))
    for seed in SEEDS:
        paths.append(P46/"data"/f"schedule_{seed}.npy")
        for arm in ARMS:
            d=cell(seed,arm)
            paths.extend(d/x for x in ("receipt.json","updates.jsonl","step_0/validation.json",
                "step_2000/model.pt","step_2000/identities.json","step_2000/validation_rows.json","step_2000/validation.json"))
            for dec in DECODERS:
                paths.extend(d/dec/x for x in ("raw.json","outcomes.json","matching.json","decode_timing.json"))
    return dict(sorted((str(p.relative_to(ROOT)),sha(p)) for p in set(paths)))

def teacher(split):
    return [dict(row,key=row["group"],split=split) for row in get(split)]

def rollout(seed,roster,checkpoint_info):
    all_rows=[]
    archive={}
    for arm in ARMS:
        for dec in DECODERS:
            root=cell(seed,arm)/dec
            raw=load(root/"raw.json")
            outcomes=load(root/"outcomes.json")
            match=load(root/"matching.json")
            reps=set(match["representatives"])
            novelty=set(match["reference_absent_or_new"])
            assert len(raw)==len(outcomes)==len(roster)==500
            for r,o,req in zip(raw,outcomes,roster,strict=True):
                assert r["request_id"]==o["request_id"]==req["request_id"]
                for key in ("token_ids","candidate_id","weight_sha"):
                    assert r[key]==o[key]
                assert r["weight_sha"]==checkpoint_info[arm]["model_sha"]
                assert r["rng_seed"]==req["rng"] and r["target_system"]==req["target_system"] and r["condition"]==req["condition"]
                _,end,status=decode_completion(r["token_ids"])
                assert end==r["first_eos"] and status==r["readout_status"]
                event_ids=r["token_ids"][:end+1] if end is not None else r["token_ids"]
                assert len(event_ids)<=WINDOW
                cid=r["candidate_id"]
                combined=dict(key=r["sample_id"],group=r["crystal_group"],request_id=r["request_id"],seed=seed,
                    group_kind="reference_condition_group",arm=arm,dec=dec,split="rollout",ids=[BOS,*event_ids],
                    energy=r["condition"]["formation_energy_per_atom"],system=r["target_system"],
                    reasonable=o["reasonable"],reconstructed=o["full_reconstruction"],status=o["status"],
                    unique=cid in reps,novel_unique=(cid in reps and cid in novelty),eos=end,readout_status=status,
                    eos_prefix_legal=r["eos_prefix_legal"],early_eos_uncovered=r["early_eos_uncovered"],rng=r["rng_seed"],
                    batch_id=r["batch_id"],historical_top1_count=r["changed_top_choice"],
                    historical_eos_rejected=r["eos_rejected_steps"],historical_masked=r["masked_steps"],
                    historical_dead=r["dead_step"],origin=str((root/"raw.json").relative_to(ROOT)),
                    token_horizon=r["token_ids"])
                all_rows.append(combined)
                archive[arm,dec,cid]=combined
    for (arm,dec,cid),a in archive.items():
        other=archive[arm,("C2" if dec=="C0" else "C0"),cid]
        assert a["rng"]==other["rng"] and a["batch_id"]==other["batch_id"]
        diff=next((t for t,(v,w) in enumerate(zip(a["ids"][1:],other["ids"][1:])) if v!=w),None)
        if diff is None:
            assert a["ids"]==other["ids"],(arm,cid)
        a["first_policy_divergence"]=diff
        a["paired_key"]=other["key"]
        if diff is not None:
            a["first_other_token"]=other["ids"][diff+1]
    return all_rows

def main():
    assert (HERE/"reports/P55_preregistered_analysis.md").exists()
    inputs=sources()
    dump(DATA/"input_sha256.json",inputs)
    assert inputs[str(START.relative_to(ROOT))]==START_SHA
    p46sealed={x.split(maxsplit=1)[1]:x.split(maxsplit=1)[0] for x in (P46/"SHA256SUMS").read_text().splitlines() if x}
    comparisons=0
    for path,digest in inputs.items():
        p=ROOT/path
        if p.is_relative_to(P46):
            rel=str(p.relative_to(P46))
            if rel in p46sealed:
                assert digest==p46sealed[rel],p
                comparisons+=1
    plan=load(P46/"config/plan.json")
    design=load(P46/"data/design_manifest.json")
    roster=load(P46/"data/roster.json")
    assert tuple(plan["seeds"])==SEEDS and (plan["batch"],plan["updates"])==(32,2000)
    assert sha(P46/"data/roster.json")==design["roster_sha"]
    records={}; covers=[]; weight_rows=[]
    for seed in SEEDS:
        schedule=P46/"data"/f"schedule_{seed}.npy"
        sched=sha(schedule)
        assert np.load(schedule,allow_pickle=False).shape==(2000,32)
        assert sched==design["schedules"][str(seed)]["sha"]
        receipts={}
        for arm in ARMS:
            d=cell(seed,arm)
            rec=load(d/"receipt.json")
            assert (rec["seed"],rec["arm"],rec["updates"],rec["data_order_sha"],rec["init_sha"])==(seed,arm,2000,sched,START_SHA)
            a=load(d/"step_2000/identities.json")
            assert a["model_sha"]==inputs[str((d/"step_2000/model.pt").relative_to(ROOT))]
            init=load(d/"step_0/validation.json")
            hist=load(d/"step_2000/validation_rows.json")
            assert len(hist)==238 and sum(x["n"] for x in hist)==rec["validation"]["2000"]["n"]
            updates=[json.loads(line) for line in (d/"updates.jsonl").read_text().splitlines()]
            lr={x["lr"] for x in updates}
            assert len(updates)==2000 and lr=={plan["lr"]}
            assert rec["counts"]["next_labels"]==design["schedules"][str(seed)]["effective_input_tokens"]
            assert rec["counts"]["future_labels"]==(design["schedules"][str(seed)]["future_labels_k2"] if arm=="M3" else 0)
            receipts[arm]=dict(seed=seed,arm=arm,model_sha=a["model_sha"],init_sha=rec["init_sha"],order_sha=sched,
                model_path=str((d/"step_2000/model.pt").relative_to(ROOT)),NTP_tokens=rec["counts"]["next_labels"],
                H2_tokens=rec["counts"]["future_labels"],steps=2000,batch=32,lr=plan["lr"],initial_nll=init["nll"],
                parameters=rec["params"],training_rng=rec["train_rng"],aux_rng=rec["head_rng"])
            weight_rows.append(receipts[arm])
            for dec in DECODERS:
                raw=load(d/dec/"raw.json")
                covers.append(dict(seed=seed,arm=arm,source=dec,rows=len(raw),positions=sum((r["first_eos"]+1 if r["first_eos"] is not None else 415) for r in raw),
                                   class_a=0,archived_per_token_logits=0,
                                   archived_mask_format="aggregate+EOS mask indices" if dec=="C2" else "no mask",
                                   class_b=len(raw),class_c=0))
        assert receipts["M1"]["initial_nll"]==receipts["M3"]["initial_nll"],seed
        assert receipts["M1"]["training_rng"]==receipts["M3"]["training_rng"]
        records[str(seed)]=receipts
        rows=rollout(seed,roster[str(seed)],receipts)
        write_rows(DATA/f"rollout_{seed}_manifest.jsonl.gz",rows)
    for name in ("A_train","A_val"):
        rows=teacher(name)
        write_rows(DATA/f"{name}_manifest.jsonl.gz",rows)
        for seed in SEEDS:
            for arm in ARMS:
                covers.append(dict(seed=seed,arm=arm,source=name,rows=len(rows),positions=sum(len(r["ids"])-1 for r in rows),
                    class_a=0,archived_per_token_logits=0,archived_mask_format="P46 NLL by sequence/role only",
                    class_b=len(rows),class_c=0))
    table(DATA/"historical_checkpoint_sha256.csv",weight_rows)
    table(DATA/"historical_position_coverage.csv",covers)
    dump(DATA/"historical_audit.json",dict(source_files=len(inputs),p46_sealed_input_matches=comparisons,
         common_backbone=START_SHA,design=design,plan=plan,weights=records,historical_position_data="B",
         searched="P46 runs, generation samples, validation, and P47 A_train/A_val observations; P47 uses M0 only and one historical K2; no matched full logits"))
    print(f"P55 locked {len(inputs)} input files, {comparisons} were checked against P46 SHA256SUMS",flush=True)

if __name__=="__main__":
    main()
