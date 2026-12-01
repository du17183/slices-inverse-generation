"""Verify historical controls, lock data sources and construct a fresh paired roster."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from data45 import START, START_SHA, VOCAB, get
from study47 import data, dump, sha

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
EXP=HERE.parent
P45=EXP/"P45_advanced_sequence_architecture"
P46=EXP/"P46_mtp_k2_replication"
P47=EXP/"P47_constraint_aware_mtp"
P49=EXP/"P49_sequential_mtp"
P48=EXP/"P48_mtp_auxiliary_task_optimization"
P27=EXP/"P27_pretrain_transfer"
DATA=HERE/"data"
RUNS=HERE/"runs"
PLAN=data(HERE/"config/plan.json")
SCHEDULE=P46/"data/schedule_42.npy"
HIST={"M1":P46/"runs/seed_42/M1","M2":P46/"runs/seed_42/M3","M5":P48/"runs/W3"}
ARMS=("M0","M1","M2","M5")


def key(*parts):
    label=":".join(map(str,(PLAN["sampling_seed_root"],*parts)))
    return int.from_bytes(sha256(label.encode()).digest()[:8],"big")


def weight(arm,step=None):
    if arm=="M0":
        return START,START_SHA,0
    if arm.endswith("_clock"):
        arm=arm.removesuffix("_clock")
        step=data(RUNS/arm/"receipt.json")["time_match"]["step"]
    step=step or PLAN["updates"]
    p=HIST.get(arm,RUNS/arm)/f"step_{step}"
    return p/"model.pt",data(p/"identities.json")["model_sha"],step


def active_arms():
    m=data(RUNS/"M3/receipt.json")["time_match"]
    return [*ARMS,"M3T"] if m["step"]!=PLAN["updates"] else list(ARMS)


def edge_distances(row):
    nodes=[]
    distances={}
    for i,(word,role) in enumerate(zip(row["ids"][1:],row["roles"],strict=True)):
        if role==1:
            nodes.append(i)
        elif role in (2,3):
            addr=int(VOCAB[word])
            assert 0<=addr<len(nodes)
            distances[i]=i-nodes[addr]
    return distances


def prepare():
    assert sha(START)==START_SHA
    assert sha(START)==START_SHA
    historic=data(P47/"data/source_lock.json")
    assert all(sha(ROOT/p)==s for p,s in historic.items())
    lock=data(P27/"data_manifest/data_lock.json")
    assert all(sha(ROOT/p)==s for p,s in lock["p26_input_sha256"].items())
    assert all(sha(P27/"data_manifest"/f"A_{d}.csv")==lock["manifest_sha256"][f"A_{d}.csv"] for d in ("train","val","test"))
    assert sha(SCHEDULE)==data(P46/"data/design_manifest.json")["schedules"]["42"]["sha"]
    for p in (P46/"config/plan.json",P48/"config/plan.json"):
        r=data(p)
        for f in ("lr","betas","weight_decay","gradient_clip","updates","batch"):
            assert r[f]==PLAN[f],(p,f)
    rep={}
    for arm,folder in HIST.items():
        p,h,k=weight(arm)
        assert sha(p)==h and k==2000
        receipt=data(folder/"receipt.json")
        assert receipt["seed"]==42 and receipt["updates"]==2000
        assert receipt.get("init_sha",receipt.get("initial_sha"))==START_SHA
        assert receipt.get("data_order_sha",receipt.get("schedule_sha"))==sha(SCHEDULE)
        lines=[json.loads(l) for l in (folder/"updates.jsonl").read_text().splitlines()]
        assert len(lines)==2000 and {x["lr"] for x in lines}=={.0001}
        assert sum(r["input_tokens"] for r in lines)==9266069
        if arm in ("M2","M5"):
            assert sum(r["future_labels"] for r in lines)==9202069
        if arm=="M5":
            assert {r["lambda2"] for r in lines}=={.75} and data(P48/"data/dev_selection.json")["arm"]=="W3"
        rep[arm]=dict(path=str(p.relative_to(ROOT)),sha256=h,checkpoint_update=k,
                      training_active_s=receipt["counts"]["step_s"],wall_s=receipt["wall_s"],
                      receipt_sha256=sha(folder/"receipt.json"),token_exposure=9266069)
    with (P45/"reports/P45_experiment_summary.csv").open() as stream:
        p45={(r["arm"],r["decode"]):int(r["unique"]) for r in csv.DictReader(stream)}
    assert [p45[a,d] for a in ("M3K2","M1") for d in ("C0","C2")]==[153,284,174,252]
    for p,word in ((P46/"reports/P46_decision.md","INCONCLUSIVE"),(P47/"reports/P47_decision.md","STOP"),
                   (P48/"reports/P48_decision.md","STOP")):
        assert word in p.read_text().splitlines()[0] or word in p.read_text().splitlines()[2]
    old=[data(P45/"data/roster.json"),*data(P46/"data/roster.json").values(),data(P47/"data/roster.json"),
         data(P48/"data/requests_dev.json"),data(P48/"data/requests_pilot.json"),data(P49/"data/requests.json")]
    old_groups={r["crystal_group"] for v in old for r in v}
    used={r["rng"] for v in old for r in v}
    train=get("A_train")
    val=get("A_val")
    gtrain={r["group"] for r in train}
    assert not (gtrain&{r["group"] for r in val})
    examples=sorted(val,key=lambda r:
        (r["group"] in old_groups,abs(r["energy"]-PLAN["target"])>PLAN["proxy_window"],key("group",r["group"])))[:50]
    assert len(examples)==50
    ro=[]
    for row in examples:
        for j in range(10):
            i=len(ro)
            ro.append(dict(request_id=f"P50-42-{i:04d}",candidate_id=i,crystal_group=row["group"],repeat=j,
                batch_id=i//20,rng=key("generation",i//20)%2**32,target_system=row["system"],
                condition={"formation_energy_per_atom":PLAN["target"]}))
    current={r["rng"] for r in ro}
    assert len(current)==25 and not used&current
    smoke_rng={key("smoke",i)%2**32 for i in (0,1)}
    assert len(smoke_rng)==2 and not smoke_rng & (current|used)
    values=[d for row in train for d in edge_distances(row).values()]
    cuts=[int(x) for x in np.quantile(values,[1/3,2/3])]
    assert 0<cuts[0]<cuts[1]
    dump(DATA/"requests.json",ro)
    dump(DATA/"identity_lock.json",dict(status="PASS",initial_sha=START_SHA,schedule_sha=sha(SCHEDULE),reused=rep,
         reference_distances=dict(n=len(values),short_max=cuts[0],middle_max=cuts[1],basis="A_train tertiles"),
         heldout_groups=len(examples),earlier_reserved_groups=len(old_groups), reused_condition_groups=sum(r["group"] in old_groups for r in examples),p26_sha=lock["p26_input_sha256"],
         historical_dependency_count=len(historic)))
    names=("A_train","A_val","A_test","B_external_train","B_external_validation","B_overlap_A_train")
    groups={}
    for name in names:
        path=P27/"data_manifest"/f"{name}.csv"
        assert sha(path)==lock["manifest_sha256"][path.name]
        with path.open() as f:
            ids=[r["Group_ID"] for r in csv.DictReader(f)]
        assert len(ids)==len(set(ids))
        groups[name]=set(ids)
    assert groups["B_overlap_A_train"] <= groups["A_train"]
    base=[groups[s] for s in ("A_train","A_val","A_test","B_external_train","B_external_validation")]
    assert not any(a & b for i,a in enumerate(base) for b in base[i+1:])
    dump(DATA/"data_counts.json",{k:len(v) for k,v in groups.items()})
    lines=["# P50｜历史基线与复用认证","",
      "P45 逐格重核 K=2 的 C0/C2 为 153/300、284/300，同曝光 MLE 为 174/300、252/300。P45 的 K=3 与 EA1 均已停止。P46 的三 seed C2 改善与整体 INCONCLUSIVE 并存。P47 CA-MTP 为 STOP。P48 的 GP/S 均未入 Pilot，W3 为按预注册规则选出的开发固定对照。",
      "M1、M2、M5 均通过模型 SHA、同一 P17 初值、P26/P27 数据、P46 seed42 批顺序、相同 AdamW 超参、2,000 更新及逐步原始曝光认证。M5 使用 P48 W3 已有 checkpoint。P50 重新采样所有比较臂。",
      "[P45 原表](../../P45_advanced_sequence_architecture/reports/P45_experiment_summary.csv) · [P46](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P47](../../P47_constraint_aware_mtp/reports/P47_decision.md) · [P48](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md) · [模型与数据 SHA](../data/identity_lock.json)"]
    (HERE/"reports/P50_project_audit.md").write_text("\n\n".join(lines)+"\n")
    print(cuts,rep,flush=True)


if __name__=="__main__":
    prepare()
