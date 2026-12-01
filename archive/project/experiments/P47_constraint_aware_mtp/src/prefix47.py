"""Replay the exact P30 sampler prefixes with no lookahead in the feature map."""
from collections import Counter
import os
import subprocess
import time

import numpy as np
from constraints import Grammar
from mask30 import Masks, Prefix
from study47 import DATA, HERE, PHASES, PLAN, ROOT, START, START_SHA, P45, P46, STOI, VOCAB, WINDOW, WIDTH
from study47 import atomic_npz, data, dump, get, order, roster, sha, v46, weight_path

G=Grammar(STOI)
ITOS={v:k for k,v in STOI.items()}
COLUMNS=("phase","n","covered","missing","u","v","remaining","min_candidate_budget",
         "candidate_budget_slack","eos_allowed","legal_count","alive","target_conflict")


def replay(inputs,observed=None,system=None):
    parser=Prefix(G)
    masks=Masks(G)
    seen_conflict=False
    states=[]
    legal=[]
    for t, token in enumerate(inputs):
        if t:
            parser.append(ITOS[token])
        remaining=WINDOW-t
        phase=parser.phase
        support=masks.allowed_ids(parser,remaining)
        key=masks.keys(parser)
        assert support is not None and len(set(support))==len(support)
        cuts=masks.cutoffs(key)
        low=cuts[0][0] if cuts else -1
        covers=parser.coverage_bits.bit_count()
        try_id=observed[t] if observed is not None else None
        conflict=try_id is not None and try_id not in support
        alive=bool(support) and not seen_conflict
        state=(PHASES.index(phase),parser.n,covers,parser.n-covers,
               parser.u if phase in ("second","image") else -1,
               parser.v if phase=="image" else -1,
               remaining,low,remaining-low if low>=0 else -1,int(STOI["<"] in support),len(support),int(alive),int(conflict))
        states.append(state)
        legal.append(support)
        if conflict or not support:
            seen_conflict=True
        # In an unlabelled replay, previous observations arrive in the next step.
        if observed is None and t+1<len(inputs) and inputs[t+1] not in support:
            seen_conflict=True
    return states,legal


def archive(split):
    rows=get(split)
    fields=np.full((len(rows),WINDOW,len(COLUMNS)),-1,dtype=np.int16)
    packs=np.zeros((len(rows),WINDOW,(WIDTH+7)//8),dtype=np.uint8)
    lengths=np.zeros(len(rows),dtype=np.int16)
    ids=np.full((len(rows),WINDOW+1),-1,dtype=np.int16)
    groups=[]
    conflicts=[]
    for i,row in enumerate(rows):
        x,y=row["ids"][:-1],row["ids"][1:]
        n=len(x)
        if not 0<n<=WINDOW:
            raise ValueError((row["group"],n))
        raw,support=replay(x,y)
        fields[i,:n]=raw
        if i%251==0:
            # independent append path: never give a future label array to the feature extractor
            raw_check,legal_check=replay(x)
            eq=np.array(raw_check)[:,:-1]==np.array(raw)[:,:-1]
            assert eq.all() and support==legal_check
        for j,keep in enumerate(support):
            for word in keep:
                packs[i,j,word//8]|=np.uint8(1<<(word%8))
            if raw[j][-1]:
                conflicts.append(dict(group=row["group"],position=j,current_phase=PHASES[raw[j][0]],
                    target=ITOS[y[j]],true_eos=y[j]==STOI["<"],alive=raw[j][-2],legal_size=raw[j][10]))
        groups.append(row["group"])
        lengths[i]=n
        ids[i,:n+1]=row["ids"]
    atomic_npz(DATA/f"{split}_prefix_state_and_legal.npz",state=fields,legal= packs,length=lengths,ids=ids,group=np.asarray(groups))
    dump(DATA/f"{split}_conflicts.json",conflicts)
    k0=fields[:,:,0]>=0
    summaries=dict(sequences=len(rows),positions=int(lengths.sum()),future=int((lengths-1).sum()),
                   conflicts=len(conflicts),groups_with_conflict=len({r["group"] for r in conflicts}),
                   empty=int((k0&(fields[:,:,10]==0)).sum()),neutral_prefixes=int((k0&(fields[:,:,11]==0)).sum()),
                   conflict_phases=dict(Counter(r["current_phase"] for r in conflicts)))
    return rows,summaries


def authenticate():
    assert sha(P46/"SHA256SUMS")=="e33ef2ae37f81849e79329fe87636500e2e2f95eff3cf785e5f6ba846ef906cd"
    assert data(P46/"data/verification.json")["status"]=="PASS"
    assert sha(START)==START_SHA
    p46plan=data(P46/"config/plan.json")
    for h in ("batch","updates","milestones","lr","betas","weight_decay","gradient_clip","target","proxy_window","long_tokens","gen_batch"):
        assert PLAN[h]==p46plan[h],h
    idx={file:val for val,file in (line.split("  ",1) for line in (P46/"SHA256SUMS").read_text().splitlines())}
    from data45 import PLAN as P45PLAN
    assert P45PLAN["lambda"]==1.
    from numpy import load
    schedule=P46/"data/schedule_42.npy"
    schedule_h=sha(schedule)
    assert schedule_h==data(P46/"data/design_manifest.json")["schedules"]["42"]["sha"]
    assert load(schedule).shape==(2000,32)
    locks=data(P46/"data/source_lock.json")
    for ref in ("src/arch46.py","src/train46.py","src/stats46.py","src/supervised_pipeline46.py","src/study46.py",
                "data/roster.json","data/schedule_42.npy","config/plan.json","data/verification.json"):
        p=P46/ref
        assert idx[ref]==sha(p)
        locks[str(p.relative_to(ROOT))]=idx[ref]
    for arm in ("A1","A2"):
        source=v46(arm)
        receipt=data(source/"receipt.json")
        assert (receipt["init_sha"],receipt["seed"],receipt["updates"],receipt["data_order_sha"])==(START_SHA,42,2000,schedule_h)
        assert receipt["counts"]["input_tokens"]==9266069
        assert receipt["counts"]["next_labels"]==9266069
        assert receipt["counts"]["future_labels"]==(9202069 if arm=="A2" else 0)
        for p in (source/"receipt.json",*weight_path(arm)[:1],source/"step_2000/identities.json"):
            check=sha(p)
            assert idx[str(p.relative_to(P46))]==check
            locks[str(p.relative_to(ROOT))]=check
    for name,digest in locks.items():
        assert sha(ROOT/name)==digest,name
    dump(DATA/"source_lock.json",locks)
    return len(locks)


def main():
    assert os.getenv("CUDA_VISIBLE_DEVICES")==""
    start=time.monotonic()
    subprocess.run(["sha256sum","--quiet","-c","config/prereg.sha256"],cwd=HERE,check=True)
    locks=authenticate()
    a={}
    for split in ("A_train","A_val"):
        _,a[split]=archive(split)
        print(split,a[split],flush=True)
    dump(DATA/"roster.json",roster())
    dump(DATA/"operation_order.json",order())
    dump(DATA/"prefix_receipt.json",dict(status="PASS",source_count=locks,columns=COLUMNS,phases=PHASES,
          split=a,wall_s=time.monotonic()-start,legal_bit_order="little",
          encoding="row is frozen P45 data45.get(split) order",vocab=WIDTH,
          capacity=WINDOW,min_cutoff_meaning="minimum P30 allowed_ids cutoff, not certified complete graph closure"))
    print("P47 CPU preflight PASS",flush=True)


if __name__=="__main__":
    main()
