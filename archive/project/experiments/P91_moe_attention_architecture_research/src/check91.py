"""Architecture preflight using frozen D20000, full length, trained routes and real cache."""
import io
import os
from pathlib import Path
import sys
import traceback

import torch
from torch.nn import functional as F

from common91 import *
from models91 import build,cache_for,Model91
import core82
from data45 import batch,EOS

def preflight(arm):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    ref=build("MLE").eval()
    net=build(arm).eval()
    data=core82.rows(20000)
    x,y,_,p,s,_=batch(data[:2])
    x,y=x[:,:47],y[:,:47]
    kwargs=dict(prop=p,sym=s)
    with torch.no_grad():
        v=net.base(x,**kwargs)[0]
        f=ref.base(x,**kwargs)[0]
        nll=lambda z:F.cross_entropy(z.transpose(1,2),y,ignore_index=-100).item()
        drift=float((v-f).abs().max())
        assert drift<8 and nll(v)-nll(f)<2.0
        if arm not in ("FactorEmb","CausalMoD"):
            assert drift<=1e-4,(arm,drift)
        changed=x.clone()
        changed[:,24:]=(changed[:,24:]+17)%183
        causal=float((v[:,:24]-net.base(changed,**kwargs)[0][:,:24]).abs().max())
        assert causal<=1e-4,(arm,causal)
        pure=net.base(x[:,:29],**kwargs)[0]
        tail=torch.full((len(x),13),EOS,dtype=torch.long)
        padded=net.base(torch.cat((x[:,:29],tail),-1),**kwargs)[0]
        pad=float((pure-padded[:,:29]).abs().max())
        assert pad<=1e-4,(arm,pad)
        longest=next(q for q in data if len(q["ids"])==416)
        a,_,_,b,c,_=batch([longest])
        small=cache_for(net.base)
        full=net.base(a,prop=b,sym=c)[0]
        assert full.shape==(1,415,183) and torch.isfinite(full).all()
        points=[]
        # Include the final position in the same context as the true 415-token forward.
        for i in range(415):
            z=small(a[:,:i+1],b,c)[0]
            if i in (0,16,100,200,300,414):
                points.append((i,float((full[:,i]-z[:,-1]).abs().max())))
        parity=max(v for _,v in points)
        assert parity<=1e-4,(arm,points)
    net.train()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        if isinstance(net.base,Model91):
            net.base.router_losses.clear()
            net.base.train_metrics.clear()
        u=net.base(x,**kwargs)[0]
        loss=F.cross_entropy(u.transpose(1,2),y,ignore_index=-100)
        if getattr(net.base,"router_losses",None):
            loss=loss+.01*torch.stack(net.base.router_losses).mean()
        loss.backward()
    new=[(n,float(w.grad.norm())) for n,w in net.named_parameters() if w.grad is not None and
         ("adapters." in n or ".codes." in n or ".read." in n or n.endswith(".tie") or (arm=="DenseWide" and (".mlp.wi." in n or ".mlp.wo." in n)))]
    core=[(n,p) for n,p in net.named_parameters() if p.grad is not None]
    assert core and all(torch.isfinite(w.grad).all() for n,w in core)
    assert len(new)>0 and max(z for _,z in new)>0,arm
    byte=io.BytesIO()
    torch.save(net.state_dict(),byte)
    byte.seek(0)
    snapshot=torch.load(byte,weights_only=True,map_location="cpu")
    net.load_state_dict(snapshot,strict=True)
    net.eval()
    with torch.no_grad():
        restore=float((net.base(x,**kwargs)[0]-v).abs().max())
    assert restore==0
    assert not torch.cuda.is_initialized()
    return dict(status="PASS",method=arm,init_logit_max_abs=drift,init_nll=nll(v),reference_nll=nll(f),causal_max_abs=causal,
                pad_max_abs=pad,full_415_cache_points=points,new_gradients=new,checkpoint_restore_max_abs=restore)

def main():
    arm=sys.argv[1]
    assert arm in ARMS[2:]
    f=D/"cpu"/f"{arm}.json"
    try:
        receipt=preflight(arm)
    except (AssertionError,RuntimeError,ValueError,TypeError,AttributeError,IndexError) as e:
        receipt=dict(method=arm,status="ENGINEERING BLOCKED",reason=repr(e),log=traceback.format_exc())
    dump(f,receipt)
    print(arm,receipt["status"],receipt.get("init_logit_max_abs"),receipt.get("reason"),flush=True)

if __name__=="__main__":
    main()
