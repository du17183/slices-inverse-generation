"""Compare with the inspected TRL formulas on finite and masked toy logits."""
import torch
import torch.nn.functional as F
from common37 import DATA,dump,gkd,teacher_logp


def test():
    torch.manual_seed(3700)
    x=torch.randn((19,13),requires_grad=True)
    y=torch.randn((19,13))
    z=1.25
    p=(x/z).log_softmax(-1)
    q=(y/z).log_softmax(-1)
    error={}
    for value in (0.,.25,.5,.75,1.):
        if value==0:
            rhs=F.kl_div(p,q,log_target=True,reduction="none").sum(-1)
        elif value==1:
            rhs=F.kl_div(q,p,log_target=True,reduction="none").sum(-1)
        else:
            b=torch.tensor(value)
            m=torch.logsumexp(torch.stack((p+torch.log1p(-b),q+torch.log(b))),dim=0)
            rhs=(value*F.kl_div(m,q,log_target=True,reduction="none")+
                 (1-value)*F.kl_div(m,p,log_target=True,reduction="none")).sum(-1)
        error[str(value)]=float((gkd(x,q,beta=value,temperature=z)-rhs).abs().max())
    mask=torch.ones_like(x,dtype=torch.bool)
    mask[:,5:]=False
    masked=teacher_logp(y,mask,z)
    v=gkd(x,masked,.5,z)
    assert torch.isfinite(v).all()
    v.mean().backward()
    assert (x.grad[~mask]>0).all()
    reverse_rejected=False
    try:
        gkd(x,masked,1.,z)
    except ValueError:
        reverse_rejected=True
    assert reverse_rejected and max(error.values())<5e-7
    dump(DATA/"gkd_formula_cpu_replay.json",dict(passed=True,temperature=z,rows=len(x),
         per_beta_max_abs_error=error,masked_reverse_kl_rejected=reverse_rejected,
         positive_off_support_logit_gradient=True))
    print(error)


if __name__=="__main__":
    test()
