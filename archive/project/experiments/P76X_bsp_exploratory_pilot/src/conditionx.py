"""P76-X conditioned NLL and independent frozen representation probes."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import warnings

import numpy as np
import torch
from torch.nn import functional as F
from pymatgen.core import Structure, Element, Composition
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from slices.core import SLICES

from bsp import BidirectionalMatterGPT
from data45 import BOS, EOS, STOI, SYSTEMS
from genx import get_case, hash_key
from trainx import OUT, DESIGN, bind, budget, dump, inputs


def encode(row):
    warnings.filterwarnings("ignore",module="pymatgen")
    r={k:row[k] for k in ("material","formula","source_eform_eV_atom","cohort")}
    try:
        s=Structure.from_dict(row["structure"])
        coder=SLICES(graph_method="econnn",relax_model="none")
        atoms,edge,img,sg=coder.structure2crystal_graph_rep(s)
        if np.max(np.abs(img))>1:
            raise ValueError("NONUNIT_IMAGE_UNREPRESENTABLE")
        words=coder.get_slices_by_strategy(4,[Element.from_Z(int(i)).symbol for i in atoms],edge,img,sg).split()
        if not words or len(words)>413 or len(atoms)>20:
            raise ValueError("NATIVE_WINDOW_OR_NODE_CAP")
        tokens=[BOS,*[STOI[t] for t in words],EOS]
        np.random.seed(760839)
        if not coder.check_SLICES(" ".join(words),strategy=4,dupli_check=False,graph_rank_check=True):
            raise ValueError("NATIVE_GRAPH_REJECTED")
        r.update(ids=tokens,energy=row["source_eform_eV_atom"],system=SpacegroupAnalyzer(s).get_crystal_system(),n_nodes=len(atoms),status="OK")
    except Exception as e:
        r.update(ids=None,status=repr(e))
    return r


def prepare():
    source=OUT.parent/"P76R_bsp_evaluation_and_training/provenance/evaluation_structures.jsonl"
    ordered=[json.loads(x) for x in source.open()]
    with ProcessPoolExecutor(max_workers=8) as pool:
        records=list(pool.map(encode,ordered,chunksize=4))
    dump(OUT/"mechanism/independent_encoding.json",records)
    print("MECHANISM ENCODE",sum(r["status"]=="OK" for r in records),len(records),flush=True)


def tensors(rows):
    lengths=torch.tensor([len(r["ids"]) for r in rows],device="cuda")
    t=int(lengths.max())
    seq=torch.tensor([r["ids"]+[EOS]*(t-len(r["ids"])) for r in rows],device="cuda")
    tar=seq[:,1:].contiguous().clone()
    tar.masked_fill_(torch.arange(t-1,device="cuda")[None,:]>=lengths[:,None]-1,-100)
    sym=torch.eye(7,device="cuda")[[SYSTEMS.index(r["system"]) for r in rows]]
    return seq,lengths,tar,sym


@contextmanager
def no_property(model):
    hook=model.prop_nn.register_forward_hook(lambda layer,args,output:layer.bias.to(output.dtype).expand_as(output).clone())
    try:
        yield
    finally:
        hook.remove()


def xfeatures(model,rows):
    result=[]
    for i in range(0,len(rows),DESIGN["train_batch"]):
        budget()
        seq,lens,_,_=tensors(rows[i:i+32])
        result.append(model.structure_features(seq,lens).float().cpu().numpy())
    return np.concatenate(result)


def composition_vector(symbol):
    x=np.zeros(118)
    obj=Composition({"Na":1,"N":1}) if symbol=="NaN" else Composition(symbol)
    for k,v in obj.fractional_composition.items():
        x[k.Z-1]=v
    return x


def decode_composition(ids):
    words={v:k for k,v in STOI.items()}
    body=[words[i] for i in ids]
    start=next(i for i,x in enumerate(body) if Element.is_valid_symbol(x))
    end=next(i for i,x in enumerate(body) if i>start and x.isdecimal())
    el=body[start:end]
    x=np.zeros(118)
    for s in el:
        x[Element(s).Z-1]+=1/len(el)
    return x,len(el)


@torch.inference_mode()
def condition_probe(model,rows,pairs):
    order=sorted(range(len(rows)),key=lambda j:hash_key("exchange",rows[j]["material"]))
    shifted=order[1:]+order[:1]
    swaps={a:rows[b]["energy"] for a,b in zip(order,shifted,strict=True)}
    report=[]
    for i in range(0,len(rows),32):
        budget()
        chunk=rows[i:i+32]
        seq,lens,tar,sym=tensors(chunk)
        valid=tar.ne(-100).sum(dim=1)
        correct=torch.tensor([r["energy"] for r in chunk],device="cuda")[:,None]
        wrong=torch.where(correct<-1.0,correct+.7,correct-.7)
        random=torch.tensor([swaps[j] for j in range(i,i+len(chunk))],device="cuda")[:,None]
        swap=torch.tensor([pairs.get(r["material"],r["energy"]) for r in chunk],device="cuda")[:,None]
        def compute(prop):
            out=model(seq[:,:-1],prop=prop,sym=sym)[0]
            return (F.cross_entropy(out.float().transpose(1,2),tar,reduction="none",ignore_index=-100).sum(1)/valid).tolist()
        result=dict(correct=compute(correct),wrong=compute(wrong),random=compute(random),same_composition=compute(swap))
        with no_property(model):
            result["no_property"]=compute(correct)
        report.extend(dict(material=r["material"],formula=r["formula"],same_composition_eligible=r["material"] in pairs,
                           **{k:v[j] for k,v in result.items()}) for j,r in enumerate(chunk))
    return report


def summarize(data):
    ref=np.array([r["correct"] for r in data])
    out=dict(correct_nll=float(ref.mean()),n=len(data))
    for k in ("wrong","random","no_property","same_composition"):
        selected=[r[k]-r["correct"] for r in data if k!="same_composition" or r["same_composition_eligible"]]
        out[k+"_minus_correct"]=float(np.mean(selected)) if selected else None
        out[k+"_n"]=len(selected)
    return out


def probe_eval(m,norm,train,rows):
    settings=BidirectionalMatterGPT(m,norm,bos=BOS,eos=EOS).cuda().eval()
    feed=[r for r in sorted(train,key=lambda r:hash_key("probe_train",r["group"])) if len(r["ids"])<=415][:512]
    with torch.inference_mode():
        x=xfeatures(settings,feed)
        tf=xfeatures(settings,rows)
    scale=StandardScaler().fit(x)
    X=scale.transform(x)
    T=scale.transform(tf)
    values=[]
    for r in feed:
        comp,n=decode_composition(r["ids"])
        values.append(np.r_[r["energy"],n,comp])
    ys=np.asarray(values)
    predicted=Ridge(alpha=8).fit(X,ys).predict(T)
    results=[]
    for r,p in zip(rows,predicted,strict=True):
        comp=composition_vector(r["formula"])
        results.append(dict(material=r["material"],formula=r["formula"],energy=r["energy"],prediction=float(p[0]),
            atom_abs_error=abs(float(p[1])-r["n_nodes"]),composition_l1=float(np.abs(p[2:]-comp).sum())))
    group=defaultdict(list)
    for r in results:
        group[r["formula"]].append(r)
    accuracy=[]
    from itertools import combinations
    for grp in group.values():
        q=[]
        for a,b in combinations(grp,2):
            dy=a["energy"]-b["energy"]
            yp=a["prediction"]-b["prediction"]
            if abs(dy)>=.05:
                q.append(.5 if yp==0 else float(dy*yp>0))
        if q:
            accuracy.append(float(np.mean(q)))
    return results,dict(fit_n=len(feed),test_n=len(results),same_formula_groups=len(accuracy),
        energy_mae=float(np.mean([abs(r["energy"]-r["prediction"]) for r in results])),
        node_mae=float(np.mean([r["atom_abs_error"] for r in results])),
        composition_l1=float(np.mean([r["composition_l1"] for r in results])),
        same_composition_ranking=float(np.mean(accuracy)) if accuracy else None)


def evaluate():
    bind()
    train,_,_,norm,_,_=inputs()
    records=json.loads((OUT/"mechanism/independent_encoding.json").read_text())
    eligible=[r for r in records if r["status"]=="OK"]
    cohorts=json.loads((OUT.parent/"P76R_bsp_evaluation_and_training/manifests/P76R_evaluation_split.json").read_text())
    by_id={r["material"]:r for r in eligible}
    pairs={}
    for group in cohorts["D3"].values():
        viable=[x for x in group if x in by_id]
        for mid in viable:
            base=by_id[mid]["energy"]
            alt=max(viable,key=lambda q:abs(by_id[q]["energy"]-base))
            if abs(by_id[alt]["energy"]-base)>=.05:
                pairs[mid]=by_id[alt]["energy"]
    lock=json.loads((OUT/"configs/execution_lock.json").read_text())
    for key in ("A0","A1","A2","A3","A4"):
        model,digest=get_case(key,norm,lock)
        results=condition_probe(model,eligible,pairs)
        dump(OUT/"mechanism"/f"condition_{key}.json",dict(weight_sha=digest,rows=results,summary=summarize(results)))
        print("CONDITION",key,summarize(results),flush=True)
        y,stats=probe_eval(model,norm,train,eligible)
        dump(OUT/"mechanism"/f"linear_{key}.json",dict(weight_sha=digest,rows=y,summary=stats))
        print("LINEAR",key,stats,flush=True)
        del model
        torch.cuda.empty_cache()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","evaluate"))
    if p.parse_args().action=="prepare":
        prepare()
    else:
        evaluate()
