"""Independent review of training clocks from the original optimizer-step logs."""
from collections import Counter
import math

import numpy as np

from common51 import DATA, EXP, P46, P48, P50, SEEN, digest, dump, load, read, table
from common43 import splitpath
from data45 import get
from study50 import weight


CONTROLS={"M1":P46/"runs/seed_42/M1","M2":P46/"runs/seed_42/M3","M5":P48/"runs/W3"}
NEW=("T4","R4","R5","L4","L5")
ARMS=("M0","M1","M2","M5",*[a for x in NEW for a in (x,x+"_clock")])


def work():
    plan=load(P50/"config/plan.json")
    schedule_path=P46/"data/schedule_42.npy"
    SEEN.update((schedule_path,splitpath("A_train"),EXP/"P27_pretrain_transfer/data_manifest/A_train.csv"))
    schedule=np.load(schedule_path,allow_pickle=False)
    train=get("A_train")
    lengths=np.asarray([len(row["ids"])-1 for row in train])[schedule]
    mapped={}
    config=load(P50/"config/mutor_plan.json")
    output=[]
    for a in ARMS:
        ckpt,expected,step=weight(a)
        saved=digest(ckpt)
        assert expected==saved,(a,ckpt)
        SEEN.add(ckpt)
        if a!="M0":
            SEEN.add(ckpt.parent/"identities.json")
        base=a.removesuffix("_clock")
        folder=CONTROLS.get(base,P50/"runs"/base)
        state=load(folder/"receipt.json") if step else {}
        rows=[__import__("json").loads(r) for r in read(folder/"updates.jsonl").splitlines()] if step else []
        updates=rows[:step]
        if updates:
            assert len(updates)==step and state["seed"]==42
            assert [r["step"] for r in updates]==list(range(1,step+1))
            assert state.get("init_sha",state.get("initial_sha"))==load(P50/"data/identity_lock.json")["initial_sha"]
            assert state.get("data_order_sha",state.get("schedule_sha"))==digest(schedule_path)
            assert np.array_equal(lengths[:step].sum(1),[r["input_tokens"] for r in updates])
        total=lambda key:math.fsum(r.get(key,0) for r in updates)
        setup=total("setup_s")+total("data_s")
        f,b,o=(total(key) for key in ("forward_s","backward_s","optimizer_s"))
        step_time=total("step_s")
        assert abs(step_time-setup-f-b-o)<3e-6
        cur=state.get("validation",{})
        if step and base in NEW:
            for mark,summary in cur.items():
                assert summary==load(folder/f"step_{mark}/validation.json")
        if a.endswith("_clock"):
            match=state["time_match"]
            assert abs(match["active_s"]-step_time)<1e-6
            assert math.fsum(r["step_s"] for r in updates[:-1])<match["target_s"]<=step_time
        register=base in ("R4","R5")
        physical_registers=int(lengths[:step].max(1).sum()*plan["batch"]) if register else 0
        if register:
            old=load(P50/"data"/f"{base}_offset_contract.json")
            assert [r["future_labels"] for r in rows]==old["future_labels_per_update"]
            range_=config[base]
            offsets=np.random.RandomState(plan["training_seed"]).randint(
                range_["offset_min"],range_["offset_max"]+1,size=plan["updates"])
            assert np.array_equal(offsets,old["offsets"])
            assert np.array_equal(np.maximum(lengths-(offsets[:,None]-1),0).sum(1),
                                  old["future_labels_per_update"])
        curve={int(k):v for k,v in cur.items()}
        original_tokens=int(total("input_tokens"))
        hist_params=54_522_880 if base=="M5" else 51_370_496
        row=dict(arm=a,step=step,checkpoint=str(ckpt.relative_to(EXP.parent)),sha256=expected,
                 training_seed=42,original_tokens=original_tokens,valid_h1=int(total("next_labels")) or original_tokens,
                 valid_aux=int(total("future_labels")),physical_register_tokens=physical_registers,
                 real_register_locations=original_tokens if register else 0,
                 setup_data_s=setup,forward_s=f,backward_s=b,optimizer_s=o,compute_phase_s=f+b+o,
                 p50_step_s=step_time,checkpoint_wall_s=state.get("wall_s") if step and not a.endswith("_clock") else None,
                 parent_run_wall_s=state.get("wall_s"),checkpoint_io_s=None,
                 total_params=state.get("params",state.get("train_params",hist_params)),
                 estimate_flops=total("estimated_train_flops") if step else 0)
        output.append(row)
        mapped[a]=dict(row=row,curve=curve)
    for arm in ("R4","R5"):
        r=mapped[arm]["row"]
        c=mapped[f"{arm}_clock"]["row"]
        assert r["sha256"]!=c["sha256"]
        # Counter contains the per-batch schedule, including arms' padded aligned durations.
        count=Counter(load(P50/"data"/f"{arm}_offset_contract.json")["offsets"][:c["step"]])
        mapped[f"{arm}_clock"]["offset_histogram"]=dict(count)
    table(DATA/"active_clock.csv",output)
    dump("training_clock.json",mapped)
    return mapped
