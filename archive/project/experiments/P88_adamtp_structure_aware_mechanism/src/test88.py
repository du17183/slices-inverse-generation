"""CPU contracts for exact native objective and future-invariant structure state."""
import json

import numpy as np
import torch

from common88 import ROOT, SEED, ARMS, ROLES, dump, read
from architecture86 import build, aux_metrics, training_stage
from data45 import batch
import core82
from events88 import parse, causal_states
from masks88 import candidates, matched, role_counts, allocate, covered_events
from train88 import explicit_loss

def run():
    torch.set_num_threads(2)
    m=ROOT/"manifests"
    core82.OUT=ROOT
    rows=core82.rows(20000)
    tape,_=core82.tape(20000,SEED)
    d=np.load(m/"adam_depths.npy",allow_pickle=False,mmap_mode="r")
    record=np.load(m/"P88_event_arrays.npz",allow_pickle=False)
    roles,ids,scores=map(record.__getitem__,("roles","event_ids","prefix_scores"))
    name=[*ARMS[3:]]
    for step in [0,1,50,250,1000,1949]:
        indices=tape[step]
        width=max(len(rows[int(i)]["ids"])-1 for i in indices)
        r=roles[indices,:width]
        e=ids[indices,:width]
        s=scores[indices,:width]
        types,valid=candidates(r)
        truth=valid & (d[indices,:width][None]>=np.array([2,3])[:,None,None])
        outputs={}
        for arm in name:
            result=matched(arm,truth,r,e,s,step+1,"joint")
            repeated=matched(arm,truth,r,e,s,step+1,"joint")
            assert np.array_equal(result[0],repeated[0])
            assert np.array_equal(result[0].sum((1,2)),truth.sum((1,2)))
            assert np.all(~result[0]|valid)
            outputs[arm]=result
        assert np.array_equal(outputs["TypeMatchedRandom"][2],role_counts(truth,types))
        assert np.array_equal(outputs["FixedCoverage"][2],outputs["StructureAware"][2])
        assert covered_events(outputs["StructureAware"][0],e,r)[3]>=outputs["StructureAware"][1]
    for row in rows[:20]:
        tokens=list(row["ids"])
        _,_,spans=parse(tokens)
        event=next(t for t in spans if t[0]=="EDGE")
        target=event[2]
        from data45 import STOI,VOCAB
        tokens[target]=STOI["ooo"] if VOCAB[tokens[target]]!="ooo" else STOI["+++"]
        _,_,changed=parse(tokens)
        s,t=causal_states(row["ids"],spans)
        ss,tt=causal_states(tokens,changed)
        assert np.array_equal(s[:target],ss[:target]) and np.array_equal(t[:target],tt[:target])
    indices=tape[0][:3]
    choices=[rows[int(i)] for i in indices]
    x,y,_,p,s,swap=batch(choices)
    width=y.shape[1]
    h=d[indices,:width]
    _,valid=candidates(roles[indices,:width])
    ref=torch.from_numpy(valid & (h[None]>=np.array([2,3])[:,None,None]))
    model=build("AdaMTP").eval()
    training_stage(model,1,1950,torch.from_numpy(h.astype(np.int64)))
    a,_,na=aux_metrics(model,x,y,p,s,swap)
    b,_,nb=explicit_loss(model,x,y,p,s,ref)
    assert torch.equal(a,b) and na==nb
    pars=(model.base.ln_f.weight,model.extra[0][-1].weight,model.extra[1][-1].weight)
    for aa,bb in zip(torch.autograd.grad(a,pars),torch.autograd.grad(b,pars),strict=True):
        assert torch.equal(aa,bb)
    assert not torch.cuda.is_initialized()
    dump(m/"P88_cpu_contract_tests.json",dict(real_batches=6,arms=name,deterministic=True,role_masks_exact=True,per_span_exact=True,
         native_objective_bitwise=True,gradients_bitwise=True,future_period_counterfactuals=20,Cuda=False))
    print("P88 CPU contract PASS",flush=True)

if __name__=="__main__":
    run()
