"""CPU-only matched role diagnostics for declared shortlisted or negative arms."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from architecture85 import build
from core85 import AUTH,OUT,SEED,read,dump,manifest,sha,uid
from data45 import START_SHA,ROLES,batch

def restoration(c):
    p=Path(c["path"])
    assert sha(p)==c["sha256"]
    m=build("MLE" if c["method"]=="Frozen" else c["method"]).base
    if c["method"]!="Frozen":
        ck=torch.load(p,map_location="cpu",weights_only=True)
        assert (ck["arm"],ck["step"],ck["seed"],ck["source_sha256"])==(c["method"],c["step"],SEED,START_SHA)
        base={k.removeprefix("base."):v for k,v in ck["model"].items() if k.startswith("base.")}
        m.load_state_dict(base,strict=True)
    return m.eval()

def describe(m):
    events={}
    for name,p in m.named_parameters():
        if name.startswith("adapters."):
            h=p.detach()
            v=dict(l2_norm=float(h.norm()),absmax=float(h.abs().max()))
            if name.endswith(("mix","alpha")):
                v["scalars"]=h.tolist()
            if name.endswith(".kernel"):
                v["per_lag_frobenius"]=h.square().sum((0,1)).sqrt().tolist()[::-1]
            if name.endswith(".gate.weight"):
                v["per_output_channel_norm"]=h.norm(dim=1).tolist()
            events[name]=v
    return events

@torch.inference_mode()
def evaluate(h, ref, rows):
    layer_values=defaultdict(list)
    hooks=[]
    active_roles=[None]
    attention_stats=defaultdict(list)
    pathway_stats=defaultdict(list)
    def gate_hook(name):
        def run(unused,inputs,out):
            g=(2*out.sigmoid())[:,1:]
            role=active_roles[0]
            for i in range(len(ROLES)):
                v=g[role==i]
                if v.numel():
                    layer_values[f"{name}/{ROLES[i]}"].append([float(v.mean()),float((v<.5).float().mean()),int(v.numel())])
        return run
    def last_attention(p_model,mode,branch,roles):
        a=branch[-1].attn
        def run(unused,args,out):
            z=out[:2,:128]
            b,t,d=z.shape
            split=lambda v:v.reshape(b,t,a.n_head,d//a.n_head).transpose(1,2)
            q,k=split(a.query(z)),split(a.key(z))
            logits=EMAIL_REDACTED(-1,-2)/(q.shape[-1]**.5)
            mask=torch.ones((t,t),dtype=torch.bool).triu(1)
            logit_p=logits.masked_fill(mask,-float("inf")).softmax(-1)
            ent=-(logit_p*logit_p.clamp_min(1e-30).log()).sum(-1).transpose(1,2)
            valid=roles[:2,:t-1].ge(0)
            if valid.any():
                attention_stats[mode].append(ent[:,1:][valid].mean(0).tolist())
        return run
    def residual_capture(vals,name):
        return lambda unused,args,out:vals.update({name:out})
    for name,m in h.named_modules():
        if name.endswith(".gate"):
            hooks.append(m.register_forward_hook(gate_hook(name)))
    store=defaultdict(list)
    event=defaultdict(list)
    phase_cos=[]
    for i in range(0,len(rows),8):
        x,y,role,p,s,_=batch(rows[i:i+8])
        valid=y.ne(-100)
        active_roles[0]=role
        values=[]
        keep=[]
        h.enabled=True
        for run,p_model in (("on",h),("off",h),("mle",ref)):
            h.enabled=run=="on"
            states=[]
            handle=p_model.linear.register_forward_pre_hook(lambda unused,args:states.append(args[0]))
            audit=[]
            residual={}
            for j,branch in enumerate((p_model.blocks_1,p_model.blocks_2)):
                if getattr(h,"method","")=="GatedAttention":
                    audit.append(branch[-1].ln1.register_forward_hook(last_attention(p_model,f"{run}/{j}",branch,role)))
                if getattr(h,"method","")=="ResFormer" and run=="on":
                    for index in (0,len(branch)-1):
                        audit.append(branch[index].attn.value.register_forward_hook(residual_capture(residual,f"{j}/{index}")))
            logit=p_model(x,prop=p,sym=s)[0]
            handle.remove()
            for other in audit:
                other.remove()
            if residual:
                for j,branch in enumerate((p_model.blocks_1,p_model.blocks_2)):
                    n=len(branch)-1
                    a,b=p_model.adapters[j][-1].mix
                    earlier=(b*residual[f"{j}/0"][:,1:][valid])
                    local=(a*residual[f"{j}/{n}"][:,1:][valid])
                    head=branch[-1].attn.n_head
                    e=earlier.reshape(-1,head,earlier.shape[-1]//head).square().sum((0,2)).sqrt()
                    w=local.reshape(-1,head,local.shape[-1]//head).square().sum((0,2)).sqrt()
                    pathway_stats[str(j)].append((e/(e+w).clamp_min(1e-12)).tolist())
            keep.append(states[0][:,1:][valid])
            per=F.cross_entropy(logit.flatten(0,1),y.flatten(),reduction="none",ignore_index=-100).reshape(y.shape)
            correct=logit.argmax(-1).eq(y)
            values.append((per,correct))
        phase_cos.extend(F.cosine_similarity(keep[0],keep[1]).tolist())
        for r,tag in enumerate(ROLES):
            g=role.eq(r)&valid
            for (loss,correct),name in zip(values,("on","off","mle"),strict=True):
                store[tag,name].extend(zip(loss[g].tolist(),correct[g].tolist(),strict=True))
        for b in range(len(x)):
            for j in range(role.shape[1]-2):
                if role[b,j:j+3].tolist()==[2,3,4]:
                    for (_,correct),name in zip(values,("on","off","mle"),strict=True):
                        event[name].append(bool(correct[b,j:j+3].all()))
    for k in hooks:
        k.remove()
    out={}
    for tag in ROLES:
        n=len(store[tag,"on"])
        if n:
            out[tag]={"n":n}
            for run in ("on","off","mle"):
                a=np.asarray(store[tag,run])
                out[tag].update({f"{run}_nll":float(a[:,0].mean()),f"{run}_acc":float(a[:,1].mean())})
    h.enabled=True
    return dict(roles=out,gate_role_statistics=dict(layer_values),
                final_layer_attention_head_entropy={k:np.mean(v,axis=0).tolist() for k,v in attention_stats.items()},
                last_layer_v_reuse_norm_fraction_by_head={k:np.mean(v,axis=0).tolist() for k,v in pathway_stats.items()},
                mean_enabled_disabled_fusion_input_cosine=float(np.mean(phase_cos)),
                complete_edge_teacher_top1={k:dict(n=len(v),correct=sum(v)) for k,v in event.items()})

def run(shortlisted,owners,contrasts):
    selected=shortlisted["diagnostic_focus"]
    targets=[selected] if selected else []
    negative=[k for k in shortlisted["ranking"] if k!=selected and k in owners["selected"] and
         manifest("test")[owners["selected"][k]]["step"]>0 and
         contrasts["selected"][k]["MLE"]["ALIGNN"]["joint"]["ci95"][1]<0]
    targets.extend(negative[:1])
    all_rows=read(Path(read(OUT/"manifests/input_identity.json")["validation_path"]))
    role_vocab=sorted({tuple(r["roles"][j:j+3]) for r in all_rows for j,k in enumerate(r["roles"]) if k==2})
    assert role_vocab==[(2,3,4)]
    examples=sorted(all_rows,key=lambda r:uid("role-diagnosis",r["group"]))[:96]
    diag={}
    for k in targets:
        basis=shortlisted["arms"][k]["basis"] if k==selected else "selected"
        p=manifest("test")[owners[basis][k]]
        baseline=manifest("test")[owners[basis]["MLE"]]
        h=restoration(p)
        ref=restoration(baseline)
        diag[k]=dict(checkpoint=p["sha256"],mle_checkpoint=baseline["sha256"],scope=basis,
                     roles_source_n=len(examples),module=describe(h),**evaluate(h,ref,examples))
    dump(OUT/"manifests/teacher_diagnostics.json",diag)
    dump(OUT/"manifests/event_width_audit.json",dict(checked_validation_rows=len(all_rows),
         runs=[list(r) for r in role_vocab],named_runs=["U","V","PERIOD"],position_width=len(role_vocab[0])))
