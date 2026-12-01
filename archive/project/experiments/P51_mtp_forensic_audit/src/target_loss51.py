"""FP32 ListNet numerical contract for score or log-probability targets."""
import json
import torch
from torch.nn import functional as F

from common51 import dump, SEEN, P50


def listnet_fp32(logits, scores, log_probability=False):
    q=scores.to(torch.float32)
    valid=q.isfinite().any(-1)
    if log_probability:
        target=q.exp()
    else:
        target=torch.softmax(q.masked_fill(~valid[...,None],0),dim=-1)
    target=target.masked_fill(~valid[...,None],0)
    log_pred=F.log_softmax(logits.to(torch.float32),dim=-1)
    loss=-(target*log_pred).sum(-1)
    return loss.sum()/valid.sum().clamp_min(1)


if __name__=="__main__":
    # Pure numerical fixtures with exact finite-distance scores plus an empty row.
    v=torch.tensor([[4096.,4095.,4091.,-float("inf")],[-float("inf")]*4])
    z=torch.tensor([[3.,-4.,0.,17.],[-3.,54.,-1.,0.]],requires_grad=True)
    log_q=torch.cat([v[:1].log_softmax(-1),v[1:]])
    a,b=listnet_fp32(z,v),listnet_fp32(z,log_q,True)
    c=-(v[0].double().softmax(-1)*z[0].double().log_softmax(-1)).sum()
    ga,gb=(torch.autograd.grad(x,z,retain_graph=True)[0] for x in (a,b))
    torch.testing.assert_close(a.double(),c,atol=2e-6,rtol=0)
    torch.testing.assert_close(a,b,atol=2e-6,rtol=0)
    torch.testing.assert_close(ga,gb,atol=2e-7,rtol=0)
    assert not torch.count_nonzero(ga[1])
    dump("listnet_numeric_test.json",{"inputs":"deterministic numeric fixtures, not model logits",
          "v1":float(a.detach()),"v2":float(b.detach()),"reference64":float(c.detach()),"status":"PASS"})
