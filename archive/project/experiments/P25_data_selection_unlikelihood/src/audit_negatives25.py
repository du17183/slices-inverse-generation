"""Cross-check certified negatives against the fixed C2 mask and reconstruct rollouts independently."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os

from common25 import HERE, CFG, jsonl, save_rows, write
from constraints import Grammar, State
from core import vocab_for
from model24 import data
from policies import allowed
from structure_eval import calculate, init, mkdir_output


def c2_matches(grammar, truth, row):
    positions={i["pos"]:i for i in row["selected"]}
    record=Counter()
    state=State(grammar)
    for i,t in enumerate(truth[:row["tokens"]]):
        if i in positions:
            q=positions[i]
            mask=allowed(state,415-i,"C2")
            for key in ("high","random"):
                record[key+"_n"]+=1
                record[key+"_excluded"]+=grammar.itos[q[key]] not in mask
        state.append(grammar.itos[int(t)])
    return record


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    root=HERE/"data/negative_rollout_endpoints"
    root.mkdir()
    metrics={}
    req=[]
    for seed in (42,43,44):
        grammar=Grammar(vocab_for("joint",seed))
        true=data("train","joint",seed)[1].numpy()
        rows=jsonl(HERE/"data"/f"negatives_cpu_{seed}.jsonl")
        state_total=Counter()
        for row in rows:
            state_total.update(c2_matches(grammar,true[row["row"]],row))
        runs=jsonl(HERE/"data"/f"rollouts_cpu_{seed}.jsonl")
        out=root/str(seed)
        mkdir_output(out)
        for index,r in enumerate(runs):
            req.append((str(out),dict(candidate_id=index,slices=r["slices"],rng_seed=CFG["certificate_seed"]+seed,
                dead_step=None,decode_this=True,sample_id=f"train:{seed}:{r['group']}",
                negative=r["negative"],seed=seed,row=r["row"],reference_eos=r["eos"])))
        metrics[seed]={"c2":dict(state_total)}
    with ProcessPoolExecutor(max_workers=16,initializer=init,initargs=(root,)) as jobs:
        outcomes=list(jobs.map(calculate,req))
    for seed in (42,43,44):
        subset=[r for r in outcomes if r["seed"]==seed]
        metrics[seed]["endpoints"]=dict(n=len(subset),
            reasonable=sum(q["reasonable"] for q in subset),
            counts=dict(Counter(r["status"] for r in subset)),
            localized=dict(Counter(r["status"] for r in subset if r["negative"])))
    save_rows(root/"all_outcomes.jsonl",outcomes)
    write(HERE/"data/negative_independent_check.json",metrics)
    print(metrics,flush=True)


if __name__=="__main__":
    main()
