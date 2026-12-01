"""Teacher-forced validation diagnostics without extending the training label pool."""
import argparse
from collections import Counter
import time

import numpy as np
import torch

from common25 import CFG,HERE,write,read,digest,save_rows
from constraints import Grammar,State
from core import vocab_for
from model24 import data,groups,load_m1
from negative25 import certified
from training_objectives import genuine_targets

TASK,SEED=CFG["initial_task"],CFG["seed"]


@torch.inference_mode()
def run(arm):
    torch.set_num_threads(6)
    started=time.monotonic()
    model,source=load_m1(TASK,SEED)
    arm_dir=HERE/"runs"/str(SEED)/arm
    path=arm_dir/"model.pt"
    sha=digest(path)
    assert sha==read(arm_dir/"training.json")["weight_sha"]
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    model.eval()
    grammar=Grammar(vocab_for(TASK,SEED))
    eos=grammar.stoi["<"]
    val=data("val",TASK,SEED)
    real=genuine_targets(val[1],eos)
    counts=Counter()
    cases=[]
    for x,y,p,s,keep in zip(*(v.split(16) for v in (*val,real))):
        ln=keep.sum(1).tolist()
        out=model(x[:,:max(ln)],prop=p,sym=s)[0]
        probabilities=out.float().softmax(dim=-1)
        pos=probabilities.argmax(-1)
        gold_probs=probabilities.gather(2,y[:,:max(ln)].unsqueeze(-1)).squeeze(-1)
        for row,n in enumerate(ln):
            state=State(grammar)
            prefix=[]
            reasons=Counter()
            repeated=wrong_repeat=0
            missed_eos=0
            for t in range(n):
                truth=grammar.itos[int(y[row,t])]
                pred=grammar.itos[int(pos[row,t])]
                reason=certified(grammar,state,prefix,pred)
                if reason is not None:
                    reasons[reason]+=1
                repeated+=int(pred in prefix)
                wrong_repeat+=int(pred!=truth and pred in prefix)
                missed_eos+=int(truth=="<" and pred!="<")
                state.append(truth)
                prefix.append(truth)
            cases.append(dict(n=n,false_eos=reasons["premature_eos"],missed_eos=missed_eos,
                reasons=dict(reasons),invalid=sum(reasons.values()),repeat=repeated,wrong_repeat=wrong_repeat,
                gold_p_sum=float(gold_probs[row,:n].sum())))
    keys=groups("val")
    for k,row in zip(keys,cases,strict=True):
        row["group"]=k
        for field in ("n","false_eos","missed_eos","invalid","repeat","wrong_repeat","gold_p_sum"):
            counts[field]+=row[field]
    save_rows(HERE/"data"/f"teacher_{arm}.jsonl",cases)
    write(HERE/"data"/f"teacher_{arm}.json",dict(counts=dict(counts),groups=len(keys),weight_sha=sha,
                                                seconds=time.monotonic()-started))
    print(arm,counts,flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--arm",choices=("U0","U1","U2","U3"),required=True)
    run(a.parse_args().arm)
