"""Teacher-forced endpoint and complete edge measurements by crystal and span."""
from collections import defaultdict

import torch
from data45 import batch

from common import PLAN
from gasrm57b import Extended, batch_route


@torch.inference_mode()
def evaluate(model, rows, device="cuda", detailed=False):
    model.eval()
    all_rows=[]
    for u in range(0,len(rows),PLAN["batch"]):
        page=rows[u:u+PLAN["batch"]]
        x,y,roles,p,s,_=batch(page)
        x,y,p,s=(v.to(device) for v in (x,y,p,s))
        if isinstance(model,Extended):
            model.routes=batch_route(page,x.shape[1],device)
        with torch.autocast(device,dtype=torch.bfloat16,enabled=device=="cuda"):
            z=model(x,p,s)
        z=z.float()
        mask=y.ne(-100)
        target=y.masked_fill(~mask,0)
        rank=(z>z.gather(-1,target[...,None])).sum(-1).add(1).cpu()
        right=z.argmax(-1).eq(y).cpu()
        top5=z.topk(5).indices.eq(target[...,None]).any(-1).cpu()
        nll=torch.nn.functional.cross_entropy(z.transpose(1,2),y,reduction="none",ignore_index=-100).cpu()
        if not bool(torch.isfinite(nll).all()):
            raise ValueError("Nonfinite validation output")
        for i,row in enumerate(page):
            length=len(row["age"])
            rr=roles[i,:length].tolist()
            pr=right[i,:length].tolist()
            rk=rank[i,:length].tolist()
            nlls=nll[i,:length].tolist()
            hits=top5[i,:length].tolist()
            bins=defaultdict(lambda:[0,0,0,0.,0.])
            edges=[]
            retrieved=[0,0]
            for t,(role,age) in enumerate(zip(rr,row["age"],strict=True)):
                if role in (2,3):
                    typ="U" if role==2 else "V"
                    level=next(j for j,h in enumerate((32,64,128,256,416)) if age<=h)
                    key=f"{typ}:{level}"
                elif role==4:
                    key="PERIOD"
                    assert rr[t-2:t]==[2,3]
                    edges.append(int(all(pr[t-2:t+1])))
                else:
                    continue
                a=bins[key]
                a[0]+=1
                a[1]+=int(pr[t])
                a[2]+=int(hits[t])
                a[3]+=nlls[t]
                a[4]+=1/rk[t]
                if role==3 and isinstance(model,Extended) and model.policy in ("A2","A3"):
                    retrieved[0]+=1
                    q=row["query"][t]  # predictor input at position t
                    ok=q>=0 and 0<=row["decl"][q]<t
                    assert ok
                    retrieved[1]+=int(ok)
            two=sum(a*b for a,b in zip(edges,edges[1:]))
            item=dict(group=row["group"], bins=dict(bins), n=length,nll_sum=sum(nlls),
                      edge_n=len(edges),edge_hit=sum(edges),consecutive_n=max(0,len(edges)-1),
                      consecutive_hit=two,retrieval_available=retrieved)
            if detailed:
                item.update(roles=rr,ages=row["age"],target_ids=row["ids"][1:],queries=row["query"][:length],
                            logits_argmax=z[i,:length].argmax(-1).tolist(),top1=pr,top5=hits,nll=nlls,rank=rk)
            all_rows.append(item)
    return all_rows


def aggregate(rows,keys,idx,n_idx=0):
    vals=[]
    for r in rows:
        vals.extend(r["bins"][key] for key in keys if key in r["bins"])
    denominator=sum(v[n_idx] for v in vals)
    return sum(v[idx] for v in vals)/denominator if denominator else 0.


def summary(rows):
    long=("V:3","V:4")
    return dict(nll=sum(x["nll_sum"] for x in rows)/sum(x["n"] for x in rows),
                long_v_accuracy=aggregate(rows,long,1),long_v_nll=aggregate(rows,long,3),
                complete_edge=sum(x["edge_hit"] for x in rows)/sum(x["edge_n"] for x in rows))
