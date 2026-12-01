"""Paired fixed C0/C2 diagnostic using the frozen P16 sampler."""
import argparse
import json
import importlib.util
import time

import torch

from common24 import P17
from common25 import CFG, HERE, ROOT, digest, write
from model24 import load_m1
from train_ul25 import TASK, SEED, ARMS, UL, gpu_gate, exclusive
from core import path_base, vocab_for
from constraints import Grammar
from kv import KVDecoder

P16_FILE = ROOT / "experiments/P16_constraint_validation/src/generate.py"
_spec = importlib.util.spec_from_file_location("p16_frozen_generation", P16_FILE)
p16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p16)


def generate(use):
    assert (p16.PLAN["t"],p16.PLAN["k"],p16.PLAN["p"],p16.PLAN["horizon"]) == (.9,50,.9,415)
    grammar = Grammar(vocab_for(TASK,SEED))
    req = [json.loads(row) for row in (path_base(TASK,SEED)/"samples.jsonl").read_text().splitlines()][:UL["generation_n"]]
    models, controls = {}, []
    started = time.monotonic()
    for arm in ARMS:
        folder=HERE/"runs"/str(SEED)/arm
        model,_=load_m1(TASK,SEED)
        weights=folder/"model.pt"
        sha=digest(weights)
        assert sha==json.loads((folder/"training.json").read_text())["weight_sha"]
        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
        model.eval().cuda()
        models[arm]=(model,sha)
        cases=req[:2]
        with torch.inference_mode():
            x, props, system=p16.p15.inputs(cases,grammar)
            r=torch.Generator(device=x.device).manual_seed(8924)
            x=torch.cat((x,torch.randint(len(grammar.stoi),(2,31),device=x.device,generator=r)),dim=1)
            estimated=KVDecoder(model)
            reference=model(x,prop=props,sym=system)[0]
            kv_logits=torch.cat([estimated(x[:,:i+1],props,system)[0] for i in range(x.shape[1])],dim=1)
            error=(reference-kv_logits).abs().max().item()
        control=dict(arm=arm,prefix_max_error=error)
        for dec in ("C0","C2"):
            seed=CFG["sampling_seed"]-1
            ref,_=p16.decode(model,grammar,cases,seed,dec)
            kv,_=p16.decode(KVDecoder(model),grammar,cases,seed,dec)
            control[dec]=ref==kv
        controls.append(control)
    cache = all(x["prefix_max_error"]<=1e-4 and x["C0"] and x["C2"] for x in controls)
    write(HERE/"data/generation_cache_contract.json",{"checks":controls,"enabled":cache,
           "prior_contract":digest(P17/"configs/kv_parity.json"),"seconds":time.monotonic()-started})
    for arm,(model,sha) in models.items():
        folder=HERE/"runs"/str(SEED)/arm/"generation"
        folder.mkdir()
        times={}
        for i in range(len(req)//UL["generation_batch"]):
            cases=req[i*UL["generation_batch"]:(i+1)*UL["generation_batch"]]
            seed=CFG["sampling_seed"]+i
            order=("C0","C2") if i%2==0 else ("C2","C0")
            exclusive(use)
            for decoder in order:
                torch.cuda.synchronize()
                start=time.monotonic()
                wrapped = KVDecoder(model) if cache else model
                tokens, receipts = p16.decode(wrapped,grammar,cases,seed,decoder)
                torch.cuda.synchronize()
                times[f"{decoder}_{i}"]=time.monotonic()-start
                path=folder/f"{decoder}_{i}.jsonl"
                partial=path.with_suffix(".partial")
                with partial.open("x") as handle:
                    for case, words, record in zip(cases,tokens,receipts,strict=True):
                        row=p16.p15.readout(case,grammar.itos,words,decoder,record,seed)
                        row.update(sample_id=f"{TASK}:{SEED}:{arm}:{decoder}:{case['candidate_id']:03d}",
                            task=TASK,train_seed=SEED,model_arm=arm,batch=i,weight_sha=sha)
                        handle.write(json.dumps(row,allow_nan=False)+"\n")
                partial.rename(path)
        write(folder/"timing.json",dict(seconds=times,gpu=use,cache=cache,weight_sha=sha))
        print(arm,times,flush=True)
    write(HERE/"data/generation_gpu_receipt.json",dict(gpu=use,seconds=time.monotonic()-started))


if __name__=="__main__":
    params=argparse.ArgumentParser()
    params.add_argument("--card",type=int,required=True)
    generate(gpu_gate(params.parse_args().card))
