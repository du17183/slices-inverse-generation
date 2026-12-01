"""Save actual dense draft laws at the frozen references and numeric corner cases."""
import numpy as np
import torch

from draft33 import build
from io33 import DATA,STOI,VOCAB,D
from io33 import dump,normalize,read
from policy33 import Cursor,certificate,choose,commit,filter_native


def audit():
    ev=read(DATA/"prefix_reference.json")
    gates=read(DATA/"cpu_gate.json")
    ref=np.load(DATA/"prefix_reference.npz",allow_pickle=False)
    cases=ref["target"]
    illegal=~ref["mask"]
    assert cases.shape[:]==(len(ev),len(VOCAB))
    assert not cases[illegal].any()
    draft,identity=build()
    assert identity==read(DATA/"draft_receipt.json")
    q0=[]
    q1=[]
    max_law_err=0.0
    for i,row in enumerate(ev):
        s=Cursor(draft.g)
        for idx in row["state"]["prefix"]:
            s.push(idx)
        assert s.evidence()=={**row["state"],"keys":[tuple(e) for e in row["state"]["keys"]]}
        for variant,sink in (("D0",q0),("D1",q1)):
            q=draft.p(s,row["mask_ids"],variant)
            assert not q[illegal[i]].any()
            overlap,err=certificate(cases[i],q)
            assert abs(overlap-row["verification"][variant]["theoretical_accept"])<1e-12
            max_law_err=max(max_law_err,err)
            sink.append(q)
    np.savez_compressed(DATA/"draft_reference.npz",D0=q0,D1=q1,case_ids=np.arange(len(ev)))
    rng=np.random.default_rng(D["seed"])
    p=np.array([1.,0.]); q=np.array([0.,1.])
    assert commit(p,q,1,rng)==(0,False)
    assert commit(q,q,1,rng)==(1,True)
    try:
        commit(p,q,0,rng)
    except ValueError:
        pass
    else:
        raise AssertionError("Zero q did not fail")
    try:
        filter_native(torch.zeros(len(VOCAB)),[()])
    except ValueError:
        pass
    else:
        raise AssertionError("Empty legal did not fail")
    a,b=STOI["Si"],STOI["O"]
    large=torch.full((len(VOCAB),),-1e10)
    large[a]=1e10
    large[b]=-1e7
    k=filter_native(large,[(a,b)])[0]
    assert float(k[a])==1 and float(k[b])==0 and torch.isfinite(k).all()
    # Confirms clipping the cumulative right edge does not select a zero-mass tail.
    assert all(choose(np.array([0.,1.,0.]),rng)==1 for _ in range(1000))
    dump(DATA/"numerics_audit.json",dict(passed=True,zero_q_fails=True,zero_p_rejects=True,
        zero_residual_no_draw=True,empty_mask_fails_before_softmax=True,stable_softmax_at_1e10=True,
        maximum_law_error=max_law_err,cases=len(ev),target_shape=list(cases.shape),
        single_step_draws_each=D["single_draws"],sequence_draws_each=gates["sequence"]["n"]))
    print(f"Saved q and verified {len(ev)}×{len(VOCAB)} reference laws")

if __name__=="__main__":
    audit()
