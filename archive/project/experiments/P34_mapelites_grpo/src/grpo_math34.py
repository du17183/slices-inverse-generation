"""Original completion-normalized outcome GRPO under a support-stable sampling law."""
import math
import torch
from io34 import B,DATA,EOS,BOS,VOCAB,SYSTEMS,WINDOW,dump

def standardized(r):
    return (r-r.mean())/(r.std(unbiased=False)+B["reward_epsilon"])

def loss(current,old,reference,alive,advantage,sizes):
    if current.shape!=old.shape or current.shape!=reference.shape or current.shape!=alive.shape:
        raise ValueError("Mismatched active completion probability shapes")
    ratio=(current-old).exp()
    eps=B["clip_epsilon"]
    a=advantage[:,None]
    left=ratio*a
    right=ratio.clamp(1-eps,1+eps)*a
    raw=torch.minimum(left,right)
    div=reference-current
    penalty=torch.expm1(div)-div
    count=alive.sum(-1)
    if torch.any(count==0):
        raise ValueError("Empty completion")
    by_completion=(((-raw+B["beta"]*penalty)*alive).sum(-1)/count)
    chunks=by_completion.split(sizes)
    value=torch.stack([x.mean() for x in chunks]).mean()
    kl=(penalty*alive).sum()/count.sum()
    clipped=((left>right)&alive).sum()/count.sum()
    return value,kl,clipped

def tensors(data,device):
    seq=[r["ids"] for r in data]
    n=[len(r) for r in seq]
    assert n and max(n)<=WINDOW and all(i>0 for i in n)
    width=max(n)
    assert all(EOS not in r[:-1] and (EOS==r[-1] or len(r)==WINDOW)
               and all(0<=t<len(VOCAB) for t in r) for r in seq)
    x=torch.tensor([[BOS,*r[:-1],*[EOS]*(width-len(r))] for r in seq],device=device)
    y=torch.tensor([[*r,*[EOS]*(width-len(r))] for r in seq],device=device)
    cond=torch.tensor([[r["target"]] for r in data],device=device,dtype=torch.float32)
    system=torch.eye(7,device=device)[[SYSTEMS.index(r["system"]) for r in data]]
    n=torch.tensor(n,device=device)
    m=torch.arange(width,device=device)<n[:,None]
    return x,y,cond,system,m

def token_lps(model,data,device,temperature,entropy=False):
    x,y,p,s,m=tensors(data,device)
    z=(model(x,prop=p,sym=s)[0].float()/temperature).log_softmax(-1)
    chosen=z.gather(2,y[:,:,None]).squeeze(-1)
    h=(-(z.exp()*z).sum(-1)*m).sum()/m.sum() if entropy else None
    return chosen,m,h

def unit():
    x=torch.tensor([[0.,0.,80.],[math.log(1.3),math.log(.2),0.]],dtype=torch.float64,requires_grad=True)
    # Force padded logits to finite extreme but remove them from the objective.
    m=torch.tensor([[True,True,False],[True,True,False]])
    old=torch.zeros_like(x)
    d=torch.tensor([1.,-1.],dtype=x.dtype)
    # In this fixture, reference=detached current, so KL is exactly zero.
    v,k,c=loss(x,old,x.detach(),m,d,[2])
    assert math.isclose(v.item(),.025,abs_tol=2e-14),v
    assert k.item()==0 and c.item()==.25
    v.backward()
    assert torch.count_nonzero(x.grad[:,2:])==0 and torch.isfinite(x.grad).all()
    assert torch.equal(standardized(torch.ones(8)),torch.zeros(8))
    y=standardized(torch.tensor([0.,1.,0.,1.]))
    assert torch.allclose(y,torch.tensor([-1.,1.,-1.,1.]),atol=3e-6)
    allzero,kl,_=loss(torch.zeros_like(old),old,old,torch.ones_like(m),torch.zeros_like(d),[1,1])
    assert allzero==kl==0
    packed=tensors([dict(ids=[2,EOS],target=-1.0,system="cubic"),
                    dict(ids=[2,3,EOS],target=-1.0,system="cubic")],"cpu")
    assert packed[-1].tolist()==[[True,True,False],[True,True,True]]
    dump(DATA/"grpo_math_cpu.json",dict(passed=True,complete_token_mask=True,manual_clipped_loss=v.item(),
        clipped_fraction=c.item(),padding_grad_0=True,homogeneous_adv=0,group_std="population"))
    print("GRPO ratio, reference, clipping, pad and constant reward PASS",flush=True)

if __name__=="__main__":
    unit()
