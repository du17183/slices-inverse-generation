"""Replay the frozen P16 C0/C2 policies without modifying their implementations."""
import importlib.util
import json
import time

import torch

from io27 import HERE,ROOT,PLAN,STOI,SYSTEMS,digest,dump,read
from model27 import model,read_weight
from constraints import Grammar
from kv import KVDecoder

file=ROOT/"experiments/P16_constraint_validation/src/generate.py"
spec=importlib.util.spec_from_file_location("p16_frozen_decode",file)
P16=importlib.util.module_from_spec(spec)
spec.loader.exec_module(P16)


def requests(offset,goal,stats):
    raw=[dict(candidate_id=offset+i,condition={"formation_energy_per_atom":goal},
              target_system=SYSTEMS[i%len(SYSTEMS)]) for i in range(PLAN["sampling_batch"])]
    value=(goal-stats["mean"])/stats["sd"]
    return raw,[dict(r,condition={"formation_energy_per_atom":value}) for r in raw]


def generate(stage,uuid,seed,stats,resource):
    assert (P16.PLAN["t"],P16.PLAN["k"],P16.PLAN["p"],P16.PLAN["horizon"])==(.9,50,.9,415)
    grammar=Grammar(STOI)
    assert grammar.stoi==STOI
    contracts={}
    for arm in PLAN["arms"]:
        parts=stage/arm
        weights=parts/"model.pt"
        sha=digest(weights)
        assert sha==read(parts/"training.json")["weight_sha256"]
        m=model()
        m.load_state_dict(read_weight(weights),strict=True)
        m.eval().cuda()
        raw,cases=requests(0,PLAN["conditional_target"],stats)
        cases=cases[:2]
        resource(uuid)
        with torch.inference_mode():
            x,p,s=P16.p15.inputs(cases,grammar)
            rng=torch.Generator(device=x.device).manual_seed(3927)
            x=torch.cat((x,torch.randint(len(STOI),(2,31),generator=rng,device=x.device)),dim=1)
            reference=m(x,prop=p,sym=s)[0]
            cache=KVDecoder(m)
            logits=torch.cat([cache(x[:,:i+1],p,s)[0] for i in range(x.shape[1])],dim=1)
            err=float((reference-logits).abs().max())
        parity={}
        for mode in PLAN["decoders"]:
            rand=PLAN["sampling_base_seed"]-1
            a,_=P16.decode(m,grammar,cases,rand,mode)
            b,_=P16.decode(KVDecoder(m),grammar,cases,rand,mode)
            parity[mode]=a==b
        contracts[arm]=dict(prefix_max_abs=err,paired_exact_token_sequences=parity)
        del m
        torch.cuda.empty_cache()
    use_cache=all(x["prefix_max_abs"]<=1e-4 and all(x["paired_exact_token_sequences"].values())
                  for x in contracts.values())
    dump(stage/"sampler_contract.json",dict(all_equal=use_cache,per_arm=contracts,cached_production=use_cache,
         frozen_source_sha256=digest(file)))
    print("Frozen C0/C2 cache gate",use_cache,flush=True)
    for arm in PLAN["arms"]:
        parts=stage/arm
        weights=parts/"model.pt"
        sha=digest(weights)
        m=model()
        m.load_state_dict(read_weight(weights),strict=True)
        m.eval().cuda()
        out=parts/"generation"
        out.mkdir()
        times=[]
        batch=PLAN["sampling_batch"]
        for i,goal in enumerate(PLAN["sampling_plan"]):
            raw,inputs=requests(i*batch,goal,stats)
            rng=PLAN["sampling_base_seed"]+i
            for mode in (PLAN["decoders"] if i%2==0 else reversed(PLAN["decoders"])):
                resource(uuid)
                torch.cuda.synchronize()
                start=time.monotonic()
                tok,rec=P16.decode(KVDecoder(m) if use_cache else m,grammar,inputs,rng,mode)
                torch.cuda.synchronize()
                dt=time.monotonic()-start
                times.append(dict(arm=arm,mode=mode,block=i,goal=goal,n=len(tok),wall_s=dt))
                target=out/f"{mode}_{i}.jsonl"
                tmp=target.with_suffix(".partial")
                with tmp.open("x") as f:
                    for r,seq,receipt in zip(raw,tok,rec,strict=True):
                        line=P16.p15.readout(r,grammar.itos,seq,mode,receipt,rng)
                        line.update(sample_id=f"P27:{seed}:{arm}:{mode}:{r['candidate_id']:03d}",
                                  block=i,model_arm=arm,train_seed=seed,checkpoint_sha256=sha)
                        f.write(json.dumps(line,allow_nan=False)+"\n")
                tmp.rename(target)
                print("GEN",arm,mode,i,len(tok),round(dt,4),flush=True)
        dump(out/"timing.json",dict(batches=times,cache=use_cache,weight_sha=sha))
        del m
        torch.cuda.empty_cache()
