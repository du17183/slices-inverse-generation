"""Paired fixed-configuration MatterGPT sampling and four historical failures."""
import argparse
import configparser
import csv
import json
import os
from pathlib import Path
import sys
import time

import torch

from constrained_sampler import filter_logits
from prefix_state_machine import PrefixState,TokenSchema
from reserve_prefix import ReserveState
from cached_mattergpt import CausalCache

TARGETS=((-2.,1.),(-1.,2.),(-2.,2.),(-1.,3.),(-1.,0.))
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent


def load(checkpoint):
    sys.path.insert(0,str(PARENT/"upstream/MatterGPT/1_train_generate"))
    from dataset import SliceDataset
    from model import MatterGPT,MatterGPTConfig
    config=configparser.ConfigParser()
    assert config.read(checkpoint.with_suffix(".ini"))
    h={k:int(v) for k,v in config["ModelParameters"].items()}
    name="clean_vocab.json"
    vocab=json.loads(checkpoint.with_name(name).read_text())["stoi"]
    model=MatterGPT(MatterGPTConfig(**h))
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    model.to("cuda").eval()
    return model,vocab,SliceDataset(None,[],vocab,h["block_size"])


@torch.inference_mode()
def rollout(model,vocab,props,syms,seed,policy,steps,cached,verify=None):
    torch.manual_seed(seed)
    inverse={i:w for w,i in vocab.items()}
    eos=vocab["<"]
    b=len(props)
    x=torch.full((b,1),vocab[">"],device="cuda",dtype=torch.long)
    class_ = ReserveState if policy in ("Reserve","Extended") else PrefixState
    schema=TokenSchema(vocab) if policy!="M0" else None
    states=[class_(schema) for _ in range(b)] if schema is not None else []
    adapter=CausalCache(model,props,syms) if cached else None
    t=time.monotonic()
    last=[]
    actual=0
    for k in range(steps):
        if adapter is not None:
            logits=adapter(x)
        else:
            logits=model(x[:,-model.block_size:],prop=props,sym=syms)[0][:,-1,:]
        actual+=1
        if verify is not None and k in (0,10,32,80,160,300,414,415,440):
            ref=model(x[:,-model.block_size:],prop=props,sym=syms)[0][:,-1,:]
            verify.append(float(torch.max(torch.abs(logits-ref)).item()))
        logits=logits/.9
        if states:
            array=[]
            for st in states:
                opts=st.allowed(steps-k)
                if policy=="EOS" and len(st.used_nodes)!=len(st.node_types):
                    opts.discard("<")
                if not opts:
                    st.phase="dead"
                    opts={"<"}
                array.append([vocab[w] for w in opts])
            mask=torch.zeros((b,len(vocab)),dtype=torch.bool)
            for i,ids in enumerate(array):
                mask[i,ids]=True
            logits=logits.masked_fill(~mask.to("cuda"),-torch.inf)
        y=torch.multinomial(torch.softmax(filter_logits(logits),dim=-1),1)
        if states:
            last=y.flatten().tolist()
            for i,st in enumerate(states):
                st.accept(inverse[last[i]])
        x=torch.cat((x,y),dim=1)
        if states and all(st.phase in ("ended","dead") for st in states):
            break
    values=x[:,1:].tolist()
    values=[v+[eos]*(steps-len(v)) for v in values]
    statuses=[st.result() for st in states] if states else ["NATIVE_FIXED_WINDOW"]*b
    return values,statuses,actual,time.monotonic()-t


def conditions(encoder,target,b,group):
    crystals=[SYSTEMS[(group*b+i)%7] for i in range(b)]
    props=torch.tensor(target,device="cuda",dtype=torch.float32).repeat(b,1)
    sym=torch.stack([encoder._encode_crystal_system(x) for x in crystals]).to("cuda")
    return crystals,props,sym


def parity(model,vocab,encoder):
    samples=[]
    for group,target in ((0,TARGETS[0]),(6,TARGETS[3])):
        crystals,props,syms=conditions(encoder,target,20,group)
        for policy in ("M0","Base"):
            seed=1609200000+group
            original,s0,_,_=rollout(model,vocab,props,syms,seed,policy,415,False)
            maxima=[]
            cached,s1,_,_=rollout(model,vocab,props,syms,seed,policy,415,True,verify=maxima)
            check={"group":group,"policy":policy,"max_abs_logit":max(maxima),
                   "token_equal_rows":sum(a==b for a,b in zip(original,cached,strict=True)),
                   "status_identical":s0==s1}
            if policy=="M0":
                torch.manual_seed(seed)
                x=torch.full((20,1),vocab[">"],device="cuda",dtype=torch.long)
                official=model.sample(x,415,temperature=.9,do_sample=True,top_k=50,top_p=.9,prop=props,sym=syms).tolist()
                assert official==original,"raw M0 formula mismatches actual native"
            samples.append(check)
    use=all(x["token_equal_rows"]==20 and x["status_identical"] and x["max_abs_logit"]<2e-4 for x in samples)
    return use,samples


def historical_traces(path):
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    bad=[r for r in rows if r["arm"]=="M1" and r["status"] in ("RULE_DEAD_END","BUDGET_INCOMPLETE")]
    assert len(bad)==4
    return bad


def run():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--phase",choices=("B","C"),required=True)
    ap.add_argument("--train-seed",type=int,required=True)
    a=ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="GPU-REDACTED"
    torch.set_num_threads(1)
    a.out.mkdir()
    m,vocab,enc=load(a.checkpoint)
    token={i:w for w,i in vocab.items()}
    use,ps=parity(m,vocab,enc)
    (a.out/"parity.json").write_text(json.dumps({"use_cache":use,"tests":ps},indent=2))
    print("parity",ps,"cache",use,flush=True)
    b=100 if a.phase=="B" else 20
    rows=[]
    for prop,target in enumerate(TARGETS):
        for batch in range(2):
            group=2*prop+batch
            crystals,p,s=conditions(enc,target,b,group)
            seed=(1609610000 if a.phase=="B" else 1609620000+100*(a.train_seed-43))+group
            per={}
            for policy in (("Base","Reserve","Extended") if a.phase=="B" else ("M0","Base")):
                n=463 if policy=="Extended" else 415
                ids,status,calls,wall=rollout(m,vocab,p,s,seed,policy,n,use)
                per[policy]=(ids,status,calls,wall)
                print(a.phase,a.train_seed,group,policy,calls,round(wall,2),flush=True)
                if a.phase=="B" and group==0 and policy=="Base":
                    eid,es,ec,ew=rollout(m,vocab,p,s,seed,"EOS",n,use)
                    assert eid==ids and es==status and ec==calls
                    (a.out/"eos_alias_validation.json").write_text(json.dumps({"status":"PASS","n":b,"wall":ew}))
            if a.phase=="B":
                per["EOS"]=per["Base"]
            for policy,(ids,status,calls,wall) in per.items():
                for i,(x,st) in enumerate(zip(ids,status,strict=True)):
                    words=[token[z] for z in x]
                    raw=" ".join(words).replace("<","").strip()
                    rows.append({"candidate_id":f"{a.phase}-{a.train_seed}-{policy}-{group*b+i:04}",
                                 "pair_id":group*b+i,"train_seed":a.train_seed,"sampling_seed":seed,
                                 "group":group,"arm":policy,"target_eform":target[0],"target_bandgap":target[1],
                                 "crystal_system":crystals[i],"max_tokens":len(x),"status":st,"SLICES":raw,
                                 "sampled_tokens":sum(w!="<" for w in words),"batch_forward_calls":calls,
                                 "batch_seconds":wall,"amortized_seconds":wall/b,"token_ids":x,
                                 "cached":use,"execution":"ALIAS_OF_BASE" if policy=="EOS" else "REAL"})
            with (a.out/"sample_progress.jsonl").open("a") as f:
                for r in rows[-len(per)*b:]: f.write(json.dumps(r,allow_nan=False)+"\n")
    if a.phase=="B":
        source=(PARENT/"p15_20261120/results/p15/rule_comparison_gpu/generation/rule_constrained_generation.jsonl")
        forensic=[]
        for r in historical_traces(source):
            group=r["group"]
            _,p,s=conditions(enc,TARGETS[group//2],20,group)
            old_id=int(r["pair_id"])%20
            for arm in ("Base","Reserve","Extended"):
                ids,status,steps,elapsed=rollout(m,vocab,p,s,r["seed"],arm,463 if arm=="Extended" else 415,use)
                forensic.append({"historical_id":r["candidate_id"],"arm":arm,"status":status[old_id],
                                 "source_token_exact":ids[old_id]==r["token_ids"],"token_ids":ids[old_id],
                                 "batch_seconds":elapsed,"calls":steps})
        (a.out/"historical_repairs.json").write_text(json.dumps(forensic,indent=2))
    with (a.out/"samples.csv").open("x",newline="") as f:
        cols=list(rows[0])
        w=csv.DictWriter(f,cols)
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    run()
