"""Real prefix and CPU cache/termination contracts before dedicated P39 inference."""
from copy import copy
from pathlib import Path
import numpy as np
import torch

from core39 import *
from cache33 import BlockCache
from infer import load_run


def fork(cache,indices):
    """A private writable KV bank and position vector for each descendant."""
    branch=copy(cache)
    assert cache.pending is None and indices
    branch.n=len(indices)
    rows=torch.tensor(indices,device=cache.device,dtype=torch.long)
    branch.bank={layer:tuple(buf.index_select(0,rows) for buf in pair) for layer,pair in cache.bank.items()}
    branch.next=[cache.next[j] for j in indices]
    branch.requests=branch.row_tokens=branch.init_calls=0
    return branch


def main():
    import infer
    infer.DEVICE="cpu"
    assert torch.cuda.is_initialized() is False
    old=read(OLD/"data/historical_lock.json")
    for name,want in old["frozen_sources"].items():
        assert digest(ROOT/name)==want,name
    for row in old["checkpoints"].values():
        assert digest(Path(row["checkpoint"]))==row["sha256"]
    p38=read(OLD/"data/counterfactual_selection.json")
    g=Grammar(STOI)
    mask=Masks(g)
    checked=0
    refs=[]
    for row in p38["positions"]:
        if row["category"]!="EOS":
            continue
        raw=ROOT/"experiments/P30_constrained_decoding/runs/C2"/row["block"]/"raw.json"
        r=next(r for r in read(raw) if r["sample_id"]==row["sample_id"])
        ids=r["token_ids"][:row["position"]]
        c=make_cursor(g,ids)
        allow=mask.allowed_ids(c,WINDOW-len(ids))
        assert len(allow)>1 and EOS in allow
        assert {STOI[t] for t in c.allowed(WINDOW-len(ids),2)}==set(allow)
        assert parse_boundary(g,c)[0]==c.n
        state=state_for(g,c)
        assert state["phase"]=="edge" and not state["partial"] and len(state["coverage"])==c.n
        left=c.fork()
        right=c.fork()
        left.push(EOS)
        right.push(next(t for t in allow if t!=EOS))
        assert left.phase=="ended" and right.phase=="second" and c.phase=="edge"
        assert set(mask.allowed_ids(right,WINDOW-len(ids)-1))=={STOI[t] for t in right.allowed(WINDOW-len(ids)-1,2)}
        assert decode_completion(ids+[EOS]*(WINDOW-len(ids)))[1]==len(ids)
        with np.load(OLD/row["tape"],allow_pickle=False) as t:
            q=t["p2"][row["tape_index"]]
            expected=conditioned(q)
            assert expected[EOS]==0 and np.allclose(expected[np.arange(N)!=EOS],q[np.arange(N)!=EOS]/sum(
                 v for i,v in enumerate(q) if i!=EOS),atol=2e-7)
            assert all(draw(expected,u) in allow and draw(expected,u)!=EOS for u in np.linspace(0,.99999,200))
        checked+=1
        if row["checkpoint"]=="baseline_eform_seed42":
            refs.append((row,ids))
    m,gram,_,_=load_run("baseline_eform_seed42")
    assert len(refs)==2
    prop=torch.tensor([[r["condition"]["formation_energy_per_atom"]] for r,_ in refs])
    sym=torch.eye(7)[[SYSTEMS.index(r["target_system"]) for r,_ in refs]]
    cache=BlockCache(m,prop,sym)
    fed=[[BOS]+y for _,y in refs]
    z=cache.verify(fed)
    cache.settle(list(map(len,fed)))
    mx=0.
    for j,seq in enumerate(fed):
        ref=m(torch.tensor([seq]),prop=prop[j:j+1],sym=sym[j:j+1])[0][0,-1]
        mx=max(mx,float((z[j,len(seq)-1]-ref).detach().abs().max()))
    assert mx<3e-5
    before={k:tuple(x.clone() for x in v) for k,v in cache.bank.items()}
    branch=fork(cache,[0,0,1])
    assert branch.n==3 and branch.bank.keys()==cache.bank.keys()
    b=next(iter(branch.bank.values()))[0]
    before_sibling=b[1].clone()
    b[0].fill_(11)
    assert torch.equal(b[1],before_sibling)
    assert all(torch.equal(x,y) for (a,b) in zip(cache.bank.values(),before.values(),strict=True) for x,y in zip(a,b,strict=True))
    for setup in ("no-eos","no-continue"):
        p=np.zeros(N)
        p[EOS if setup=="no-continue" else BOS]=1
        try:
            conditioned(p)
        except ValueError:
            pass
        else:
            raise AssertionError("Degenerate split must fail")
    seeds={seed_for("pilot_v1","B1",i,rep) for i in range(128) for rep in (0,1)}
    assert len(seeds)==256 and not seeds.intersection(
        seed_for("confirm_v1","B1",i,rep) for i in range(128) for rep in (0,1))
    old["pilot_seed"]=42
    old["confirm_domain"]="confirm_v1"
    dump(DATA/"frozen_inputs.json",old)
    dump(DATA/"cpu_gate.json",dict(status="PASS",old_prefixes_only_for_tests=checked,model_weights_checked=9,
        two_real_cache_prefixes=2,max_cpu_causal_logit_error=mx,cache_sibling_and_parent_isolated=True,
        degenerate_distribution_rejected=True,seed_domain_collisions=0,cuda_initialized=False))
    print("CPU state, historical proof, cache isolation and probability PASS",mx,flush=True)


if __name__=="__main__":
    main()
