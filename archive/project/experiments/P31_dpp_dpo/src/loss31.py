"""Standard sequence-level DPO and exact supervision counting for native MatterGPT."""
import math
import torch
import torch.nn.functional as F

from io31 import BOS,EOS,VOCAB,SYSTEMS


def pack(batch,device):
    if any(not r["target_ids"] or r["target_ids"][-1]!=EOS
           or any(i in (BOS,EOS) or not 0<=i<len(VOCAB) for i in r["target_ids"][:-1])
           for r in batch):
        raise ValueError("Each target must contain tokens through exactly one first EOS")
    lengths=[len(r["target_ids"]) for r in batch]
    width=max(lengths)
    x=[]; y=[]
    for r,k in zip(batch,lengths,strict=True):
        pad=[EOS]*(width-k)
        x.append([BOS,*r["target_ids"][:-1],*pad])
        y.append([*r["target_ids"],*pad])
    p=torch.tensor([[r["target"]] for r in batch],device=device,dtype=torch.float32)
    system=F.one_hot(torch.tensor([SYSTEMS.index(r["system"]) for r in batch],device=device),7).float()
    x,y,n=[torch.tensor(a,device=device,dtype=torch.long) for a in (x,y,lengths)]
    mask=torch.arange(width,device=device)<n[:,None]
    return x,y,p,system,mask


def token_lps(logits,target,mask):
    assert logits.ndim==3 and logits.shape[:2]==target.shape==mask.shape
    lps=logits.float().log_softmax(-1).gather(-1,target.unsqueeze(-1)).squeeze(-1)
    return (lps*mask).sum(-1)


def dpo(logwinner,logloser,ref_win,ref_los,beta):
    margin=(logwinner-logloser)-(ref_win-ref_los)
    return -F.logsigmoid(beta*margin).mean(),margin


def unit():
    words=[i for i in range(len(VOCAB)) if i not in (EOS,BOS)]
    data=[dict(target_ids=[words[3],EOS],target=-1.,system="cubic"),
          dict(target_ids=[words[2],words[1],words[0],EOS],target=-1.,system="cubic")]
    x,y,p,s,m=pack(data,"cpu")
    assert x[0].tolist()==[BOS,words[3],EOS,EOS]
    assert m.long().sum(1).tolist()==[2,4]
    # Uniform logits make manual masked sequence sums exact up to floating point.
    vals=torch.zeros((2,4,len(VOCAB)),requires_grad=True)
    lp=token_lps(vals,y,m)
    assert torch.allclose(lp,-torch.log(torch.tensor(len(VOCAB)))*torch.tensor([2.,4.]))
    noisy=vals.detach().clone()
    noisy[0,2:,EOS]=150.
    assert torch.equal(lp,token_lps(noisy,y,m))
    l,z=dpo(lp[0:1],lp[1:2],lp[0:1].detach(),lp[1:2].detach(),.1)
    assert torch.allclose(l,torch.tensor(math.log(2))) and z.item()==0.
    l.backward()
    assert torch.equal(vals.grad[0,2:],torch.zeros_like(vals.grad[0,2:]))
    assert vals.grad[0,0,words[3]]<0 and vals.grad[1,0,words[2]]>0
    for invalid in ([EOS,words[5]],[BOS,EOS],[words[5]],[words[2],EOS,EOS]):
        try:
            pack([dict(data[0],target_ids=invalid)],"cpu")
        except ValueError:
            pass
        else:
            raise AssertionError(invalid)
    from io31 import DATA,dump
    dump(DATA/"dpo_cpu_contract.json",dict(passed=True,precision="float32 full logits",
         exact_first_eos=True,mask_padding=True,reference_equality_loss=float(l.detach()),
         condition_tokens_oob_targets=True,normalized_by_length=False,invalid_completions_tested=4))
    print("DPO sequence loss verified: summed EOS-inclusive token log-probability",flush=True)

if __name__=="__main__":
    unit()
