"""Stress pointer prefix locality with an active gate and distinct future declarations."""
import os

import torch

from combination import build
from data45 import BOS, STOI
from models92 import full_state, cache_for
from prep import ROOT, dump


def idx(words):
    return torch.tensor([[BOS,*[STOI[w] for w in words]]])


@torch.inference_mode()
def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(3)
    model=build("PRA-K2",9301).eval()
    model.base.structure.gate.bias.fill_(3.)
    ref=idx(["Si","O","Li","O","0","1","+oo","0","2","o+o","1","3","oo+"])
    alternate=idx(["Si","O","B","N","0","1","+oo","0","2","o+o","1","3","oo+"])
    p=torch.tensor([[-1.]])
    s=torch.eye(7)[:1]
    a,ft,_=model(ref,p,s,aux=True)
    b,ft2,_=model(alternate,p,s,aux=True)
    measured={}
    for label,v,w in (("t1",a,b),("t2",ft[0],ft2[0])):
        measured[label]=float((v[:,:3]-w[:,:3]).abs().max())
        assert measured[label]<1e-5
    meta=full_state(ref,model.base.roles,model.base.endpoint,model.base.periods)
    counts=meta["n"][0].tolist()
    assert counts[:6]==[0,1,2,3,4,4]
    dec=cache_for(model.base)
    arr=[]
    for n in range(1,ref.shape[1]+1):
        r=dec(ref[:,:n],p,s)[0]
        arr.append(r)
        assert int(dec.state.n.item())==counts[n-1]
    torch.testing.assert_close(torch.cat(arr,1),a,rtol=0,atol=1e-4)
    shifted=ref.clone()
    shifted[0,5]=STOI["2"]
    b=model(shifted,p,s)
    # Different current u changes later predictions, confirming the check observes active logits.
    assert float((b[:,6:]-a[:,6:]).abs().max())>1e-5
    q=dict(status="PASS",gate=float(torch.sigmoid(torch.tensor(3.))),past_logit_drift=measured,
           legal_nodes_per_visible_prefix=counts,t2_pointer_candidates=0)
    dump(ROOT/"manifests/active_pointer_causality_cpu.json",q)
    print(q)


if __name__=="__main__":
    main()
