"""Freeze full-sequence exposure, objective and row/token budgets before GPU updates."""
from collections import Counter
import random

from io32 import DATA, D, EOS, M, P27, STOI, digest, dump, read, rows, seed
from prep_dpo31 import exact_lengths


def training_row(r):
    return dict(target_ids=r["content_eos"],target=r["model_condition"].get("eform",r["model_condition"].get("formation_energy_per_atom")),
                system=r["system"],crystal_group=r["crystal_group"],risk=r["risk"])


def freeze():
    labels=DATA/"risk_labels.json"
    gate=read(DATA/"mrt_risk_gate.json")
    if not gate["passed"]:
        return
    source=read(DATA/"mixed_pools.json")
    train={s["meta"]["condition_id"]:s for s in source if s["meta"]["split"]=="train"}
    positive={s["sample_id"]:training_row(s) for r in train.values() for s in r["items"] if s["risk"]==0}
    original={r["Group_ID"]:dict(target_ids=[*[STOI[w] for w in r["SLICES"].split()],EOS],
            target=float(r["Energy"]),system=r["Crystal_System"],crystal_group=r["Group_ID"])
            for r in rows(P27/"data_manifest/A_train.csv")}
    staged=[]
    rng=random.Random(seed("schedule"))
    cohort=sorted(train)
    pools_per_step=2
    while len(staged)<M["updates"]*pools_per_step:
        cycle=cohort.copy()
        rng.shuffle(cycle)
        staged.extend(cycle)
    staged=staged[:M["updates"]*pools_per_step]
    assert len(set(staged))==len(cohort)
    lots=[[s["sample_id"] for s in train[k]["items"]] for k in staged]
    chunks=[lots[i:i+pools_per_step] for i in range(0,len(lots),pools_per_step)]
    packed=[sum(step,[]) for step in chunks]
    bank={s["sample_id"]:training_row(s) for k in train for s in train[k]["items"]}
    negatives=[k for lot in packed for k in lot if bank[k]["risk"]==1]
    substitute=iter(exact_lengths(positive,[len(bank[k]["target_ids"]) for k in negatives],rng))
    rft=[[k if bank[k]["risk"]==0 else next(substitute) for k in lot] for lot in packed]
    assert next(substitute,None) is None
    mle_alloc=iter(exact_lengths(original,[len(bank[k]["target_ids"]) for lot in packed for k in lot],rng))
    mle=[[next(mle_alloc) for k in lot] for lot in packed]
    assert next(mle_alloc,None) is None
    schedules={"M1":mle,"M2":rft,"M3":packed}
    stores={"M1":original,"M2":bank,"M3":bank}
    budgets={a:dict(updates=len(schedule),rows=sum(map(len,schedule)),
                 train_tokens=sum(len(stores[a][k]["target_ids"]) for s in schedule for k in s),
                 unique_sequences=len(set(k for s in schedule for k in s)),
                 actual_candidate_rows=(sum(map(len,schedule)) if a!="M1" else 0),
                 positive_rows=sum(stores[a][k].get("risk")==0 for s in schedule for k in s))
             for a,schedule in schedules.items()}
    assert len({(g["updates"],g["rows"],g["train_tokens"]) for g in budgets.values()})==1
    assert all(k in positive for lot in rft for k in lot)
    dump(DATA/"mrt_schedule.json",dict(budgets=budgets,condition_order=staged,schedules=schedules,conditions_per_step=pools_per_step,
         candidate_rows_per_pool=[list(map(len,lots)) for lots in chunks],
         risk_labels_sha=digest(labels),mixed_pools_sha=digest(DATA/"mixed_pools.json")))
    print("MATCHED SUPERVISION",budgets,flush=True)


if __name__=="__main__":
    from risk32 import finalize
    finalize(read(DATA.parent/"runs/pool/outcomes.json"))
    freeze()
