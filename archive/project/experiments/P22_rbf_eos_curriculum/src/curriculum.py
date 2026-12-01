"""Verify equal exposure for an EOS curriculum after an independent signal passes."""
from collections import Counter,defaultdict
import csv
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from common import DESIGN,HERE,ROOT,lines,load,records,write


def spread(sorted_slots):
    parts=np.array_split(sorted_slots,3)
    return [int(x[j]) for j in range(max(map(len,parts))) for x in parts if j<len(x)]


def controlled_order(order,bins,difficulty,epoch):
    slots=defaultdict(list)
    for i in order:
        slots[bins[i]].append(i)
    for k,items in slots.items():
        items.sort(key=lambda i:difficulty[i])
        if epoch==1:
            slots[k]=spread(items)
    take=Counter()
    out=[]
    for i in order:
        bucket=bins[i]
        out.append(slots[bucket][take[bucket]])
        take[bucket]+=1
    return out


def main():
    gate=load(HERE/"data/eos_difficulty.json")
    if gate["status"]!="GO":
        print("STOP: EOS ranking gate did not authorize a P22 curriculum design")
        return
    source=records()
    ids=sorted(g for g,r in source.items() if r["split"]=="train")
    population={r["group"]:r for r in lines(ROOT/"experiments/P21_condition_curriculum/data/graph_features.jsonl")
                if r["split"]=="train"}
    lens=np.asarray([len(source[g]["words"])+1 for g in ids])
    nodes=np.asarray([population[g]["n_atoms"] for g in ids])
    predictions={}
    with (HERE/"data/eos_predictors.csv").open() as sourcefile:
        for r in csv.DictReader(sourcefile):
            if r["split"]=="train_oof" and r["arm"] in ("E2","E3"):
                predictions[int(r["seed"]),r["group"],r["arm"]]=float(r["predicted"])
    results={}
    data={}
    arms=("S0","S1","S2")
    for seed in DESIGN["seeds"]:
        rng=np.random.default_rng(221122300+seed)
        delta=np.asarray([predictions[seed,g,"E3"]-predictions[seed,g,"E2"] for g in ids])
        difficulty=np.zeros(len(ids))
        for n in set(nodes):
            take=nodes==n
            difficulty[take]=(rankdata(delta[take])-.5)/int(take.sum())
        runs={k:[] for k in arms}
        receipts={k:[] for k in arms}
        common=[]
        for epoch in range(3):
            idx=rng.permutation(len(ids))
            periods=sorted(idx,key=lambda i:(int(nodes[i])//3,int(lens[i])//48))
            batches=[]
            for start in range(0,len(periods),128):
                bucket=rng.permutation(periods[start:start+128])
                batches.extend(bucket[i:i+16].tolist() for i in range(0,len(bucket),16))
            assert len(batches[-1])==15
            assert all(len(x)==16 for x in batches[:-1])
            stable_key=[(int(np.mean(nodes[b]))//3,int(np.mean(lens[b]))//48) for b in batches]
            scores=[float(difficulty[b].mean()) for b in batches]
            base=rng.permutation(len(batches)-1).tolist()
            current={"S0":base}
            current["S1"]=sorted(base,key=lambda i:float(lens[batches[i]].mean())) if epoch<2 else base
            if epoch==1:
                current["S1"]=spread(current["S1"])
            current["S2"]=controlled_order(base,stable_key,scores,epoch) if epoch<2 else base
            assert [stable_key[i] for i in current["S2"]]==[stable_key[i] for i in base]
            common.append([[ids[j] for j in b] for b in batches])
            for arm,seq in current.items():
                full=[*seq,len(batches)-1]
                assert sorted(full)==list(range(len(batches)))
                assert [len(batches[i]) for i in full]==[16]*(len(full)-1)+[15]
                groups=[j for i in full for j in batches[i]]
                assert len(groups)==len(ids)==len(set(groups))
                rows=[j for i in full[:len(full)//4] for j in batches[i]]
                receipts[arm].append(dict(updates=len(full),groups=len(groups),
                    effective_tokens=int(lens[groups].sum()),padded_tokens=sum(len(batches[i])*int(lens[batches[i]].max()) for i in full),
                    first_quarter_mean_eos_residual_percentile=mean(float(difficulty[j]) for j in rows),
                    first_quarter_mean_length=mean(float(lens[j]) for j in rows),
                    first_quarter_mean_nodes=mean(float(nodes[j]) for j in rows)))
                runs[arm].append(full)
            fields=("updates","groups","effective_tokens","padded_tokens")
            assert len({tuple(v[epoch][key] for key in fields) for v in receipts.values()})==1
        results[str(seed)]=receipts
        data[str(seed)]=dict(batch_members=common,order=runs)
    write("data/eos_curriculum_schedule.json",data)
    write("data/eos_curriculum_dry_run.json",dict(by_seed=results,passed=True,
        optimizer_plan={"method":"AdamW","learning_rate":5.e-5,"warmup_steps":25,"floor":1.e-5,
                       "steps_total":357,"same_seed_per_comparison":True},
        scope="CPU order-only, no trained course"))
    print("PASS: equal-step bucket-matched S0/S2 schedules, equal token totals and exposures",flush=True)


if __name__=="__main__":
    main()
