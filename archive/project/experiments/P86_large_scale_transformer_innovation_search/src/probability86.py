"""Native grammar masks on shared held-out prefixes, without a CUDA forward."""
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from architecture86 import build
from core86 import OUT, EXP, SEED, manifest, read, dump, sha, uid
from data45 import START_SHA, ROLES, batch
from diagnose82 import mask_for

FEATURES=("legal_mass","rejected_mass","entropy","legal_entropy","true_probability",
          "legal_true_probability","true_rank","legal_true_rank","top1_rejected","true_illegal")
ROLES_PLUS=(*ROLES,"EOS_opportunity","ALL")

def model(c, historical=False):
    path=Path(c["path"])
    assert sha(path)==c["sha256"]
    use=build
    if historical:
        from architecture85 import build as use
    m=use("MLE" if c["method"]=="Frozen" else c["method"])
    if c["method"]!="Frozen":
        record=torch.load(path,map_location="cpu",weights_only=True)
        assert (record["arm"],record["step"],record["seed"],record["source_sha256"])==(
               c["method"],c["step"],c["training_seed"],START_SHA)
        m.load_state_dict(record["model"],strict=True)
    return m.base.eval()

def numbers(logits, legal, target):
    assert torch.isfinite(logits).all()
    valid=target.ge(0)
    tgt=target.clamp_min(0)[...,None]
    dist=logits.log_softmax(-1)
    prob=dist.exp()
    mass=(prob*legal).sum(-1)
    exists=legal.any(-1)
    actual=legal.gather(-1,tgt).squeeze(-1)
    maxid=logits.argmax(-1,keepdim=True)
    support=legal | (~exists[...,None])
    norm=logits.masked_fill(~support,-torch.inf).log_softmax(-1)
    entropy=-(norm.exp()*norm.masked_fill(~support,0.)).sum(-1)
    chosen=logits.gather(-1,tgt)
    base_rank=1+(logits>chosen).sum(-1)
    legal_rank=1+((logits>chosen)&legal).sum(-1)
    z=torch.stack((mass,1-mass,-(dist*prob).sum(-1),entropy,
        prob.gather(-1,tgt).squeeze(-1),norm.gather(-1,tgt).exp().squeeze(-1),
        base_rank,legal_rank,(~legal.gather(-1,maxid).squeeze(-1)).float(),(~actual).float()),-1)
    z[...,FEATURES.index("legal_entropy")].masked_fill_(~exists, float("nan"))
    z[...,FEATURES.index("legal_true_probability")].masked_fill_(~exists,float("nan"))
    z[...,FEATURES.index("legal_true_rank")].masked_fill_(~actual,float("nan"))
    z[~valid]=float("nan")
    return z.numpy()

def groups(rows):
    ans=[]
    for i in range(0,len(rows),8):
        mini=rows[i:i+8]
        x,y,_,p,s,_=batch(mini)
        legal,role,miss,eos=mask_for(mini)
        ans.append((x,y,p,s,torch.from_numpy(legal),role,miss,eos))
    return ans

@torch.inference_mode()
def evaluate(net,blocks,temp):
    sums=defaultdict(lambda:np.zeros(len(FEATURES)))
    sizes=defaultdict(lambda:np.zeros(len(FEATURES),dtype=np.int64))
    counts=defaultdict(lambda:dict(n=0,forced=0,zero=0,multichoice=0))
    raw=[]
    hits=0
    for x,y,p,s,legal,role,miss,eos in blocks:
        logits=net(x,prop=p,sym=s)[0].float()/temp
        z=numbers(logits,legal,y)
        n=legal.sum(-1).numpy()
        valid=y.numpy()>=0
        raw.append(z[valid])
        hits+=int((logits.argmax(-1)==y).sum())
        for tag in ROLES_PLUS:
            g=eos if tag=="EOS_opportunity" else valid if tag=="ALL" else role==ROLES.index(tag)
            for suffix,sel in (("all",g),("multichoice",g&(n>1))):
                k=f"{tag}/{suffix}"
                a=z[sel]
                sums[k]+=np.nansum(a,axis=0,dtype=np.float64)
                sizes[k]+=np.isfinite(a).sum(0)
                counts[k]["n"]+=int(sel.sum())
                counts[k]["forced"]+=int((sel&(n==1)).sum())
                counts[k]["zero"]+=int((sel&(n==0)).sum())
                counts[k]["multichoice"]+=int((sel&(n>1)).sum())
    out={k:dict(**v,**{f:float(s/n) if n else None for f,s,n in zip(FEATURES,sums[k],sizes[k],strict=True)})
         for k,v in counts.items()}
    return dict(roles=out,accuracy=hits/counts["ALL/all"]["n"],physical_CPU_forwards=len(blocks)),np.concatenate(raw)

def observed(phase,key):
    records=[r for p in sorted((OUT/phase/"generation"/key).glob("block_*.json")) for r in read(p)["records"]]
    g=[r for r in records if "masked_steps" in r]
    cnt=sum(r["masked_steps"] for r in g)
    changes=sum(r["changed_top_choice"] for r in g)
    return dict(N=len(records),trace_rows=len(g),masked_steps=cnt,changed_top_choice=changes,
        mask_top_change_rate=changes/cnt if cnt else None,dead_prefix=sum(r.get("dead_step") is not None for r in g))

def run(a,owners,c,pairs):
    from report86 import md,table,num,compare,list_names
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    f=OUT/"manifests/input_identity.json"
    v=Path(read(f)["validation_path"])
    rows=sorted(read(v),key=lambda r:uid("grammar-probability",r["group"]))[:48]
    assert len(rows)==48 and len({r["group"] for r in rows})==48
    blocks=groups(rows)
    sel=owners["selected"]
    candidates={}
    for m in a["ranking"]:
        q=compare(c,"selected",m)
        if q and manifest("test")[sel[m]]["step"]>0 and (q["ci95"][1]<0 or q["delta_pp"]>=3):
            candidates[m]="selected"
    for m in a["shortlist"]:
        candidates.setdefault(m,a["arms"][m]["paths"][0])
    panels={k:(manifest("test")[sel[k]],False) for k in ("MLE","K2")}
    # Keep an actual learned model when independent selection returns the unmodified base.
    from panels86 import candidate
    for k in ("MLE","K2"):
        if not panels[k][0]["step"]:
            panels[k+"/trained"]=(candidate(k,"step_2000"),False)
    panels.update({m:(manifest("test")[owners[b][m]],False) for m,b in candidates.items()})
    prev=EXP/"P85_transformer_architecture_benchmark/test/configs/cases.json"
    panels["P85 Gated Attention"]=(read(prev)["GatedAttention-s2000"],True)
    result={}
    raw={}
    for name,(q,past) in panels.items():
        t=time.monotonic()
        v,w=evaluate(model(q,past),blocks,q["temperature"])
        result[name]=dict(checkpoint=q["sha256"],step=q["step"],wall_s=time.monotonic()-t,**v)
        raw[name]=w
    dump(OUT/"manifests/probability_analysis.json",dict(validation_path=str(Path(read(f)["validation_path"])),
        group_order=[r["group"] for r in rows],features=list(FEATURES),rows=result))
    np.savez_compressed(OUT/"manifests/probability_raw.npz",**raw)
    trace={m:observed("test",k) for m,k in sel.items()}
    dump(OUT/"manifests/C2_live_mask_trace_summary.json",trace)
    body=table(("方法","角色","多选位置","合法质量","全表熵","合法熵","合法目标排名","被屏蔽 Top1","教师前缀 Token 准确率"),
        ([m,k.split("/")[0],z["n"],num(z["legal_mass"],5),num(z["entropy"],5),num(z["legal_entropy"],5),
          num(z["legal_true_rank"],4),num(z["top1_rejected"],5),num(100*q["accuracy"],2)]
        for m,q in result.items() for k,z in q["roles"].items() if k.endswith("multichoice")))
    live=table(("方法","请求","实际约束位置","原始首选被拒次数","比率","死前缀"),
        ([m,z["N"],z["masked_steps"],z["changed_top_choice"],num(z["mask_top_change_rate"],5),z["dead_prefix"]] for m,z in trace.items()))
    note=f"模块干预的配对结果保存于 [回执](../manifests/diagnostic_paired.json)，方法 {pairs['method']}。" if pairs else "没有完成自由生成关模块对照。"
    md("probability_distribution_analysis","# C2 概率诊断\n\n同一 48 条历史验证前缀，使用冻结 grammar，层叠 Top-k/p 之前统计。"
       +"列中概率按配置温度计算，合法真值排名只统计在支持集内的真值。空、单一可选、合法真值缺失单独入账。正式生成的按步计数另表。\n\n"
       +body+"\n\n"+live+"\n\n教师强制统计可区分概率质量流向、分布集中和真值排名，不能代替自由生成因果证据。"
       +"实际 C2 轨迹只保存屏蔽计数，拒绝概率质量来自同前缀诊断。"+note+"\n\n[逐 Token 数组](../manifests/probability_raw.npz) · [全部角色汇总](../manifests/probability_analysis.json)。")

if __name__=="__main__":
    x=torch.tensor([[[2.0,1.0,0.0],[0.,0.,0.],[0.,0.,0.]]])
    y=torch.tensor([[1,2,-100]])
    legal=torch.tensor([[[False,True,True],[False,False,False],[True,False,True]]])
    w=numbers(x,legal,y)
    assert 0<w[0,0,0]<1 and w[0,0,8]==1 and w[0,0,7]==1 and np.isnan(w[0,1,3])
    assert np.isnan(w[0,2]).all()
    print("probability example PASS")
