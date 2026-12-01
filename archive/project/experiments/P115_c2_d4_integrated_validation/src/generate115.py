"""Generate only missing C0 completions with the same B2 and exact saved RNG tape."""
import hashlib
import os
import socket
import sys
import time

import numpy as np
import torch
from b2_prompt import PromptCache, ScopedScheduler
from benchmark import draw, p16, tensor_inputs
from comb112 import dense_check
from generate113 import load_model
from inference.scheduler_interface import SchedulerConfig
from request_state_manager import stream

from core115 import *


class EntireVocabulary:
    def __init__(self, vocab_size):
        self.ids=tuple(range(vocab_size))

    def allowed_ids(self, prefix, remaining):
        return self.ids


class CheckedPrompt(PromptCache):
    def __init__(self, service, original):
        super().__init__(service)
        self.validator=original

    def prefill(self, slots, prop, sym):
        masks=self.service.masks
        self.service.masks=self.validator
        try:
            super().prefill(slots,prop,sym)
        finally:
            self.service.masks=masks


class B2Unmasked(ScopedScheduler):
    def __init__(self,model,grammar,config,device,trace=False):
        super().__init__(model,grammar,config,device,trace=trace)
        self.cache=CheckedPrompt(self,self.masks)
        self.masks=EntireVocabulary(len(grammar.stoi))


@torch.inference_mode()
def b0_reference(model, grammar, specs, steps=None):
    """A static-row dense fallback, recomputing causal prefixes and retaining finished slots."""
    assert 1<=len(specs)<=20
    device=next(model.parameters()).device
    prop,sym=tensor_inputs(specs,grammar,device)
    eos=grammar.stoi["<"]
    bos=grammar.stoi[">"]
    sequences=[[bos]+list(r["prompt"]) for r in specs]
    uniforms=[stream(r) for r in specs]
    active=[True]*len(specs)
    first=None
    loops=0
    while any(active) and (steps is None or loops<steps):
        prefixes=[ids[:415] for ids in sequences]
        lengths=[len(ids) for ids in prefixes]
        width=max(lengths)
        batch=[ids+[eos]*(width-len(ids)) for ids in prefixes]
        tokens=torch.tensor(batch,device=device)
        logits=model(tokens,prop=prop,sym=sym)[0][list(range(len(sequences))),[n-1 for n in lengths]]
        filtered=p16.p15.filtered(logits/.9,50,.9)
        u=torch.as_tensor([uniforms[i][z-1] if active[i] else 0. for i,z in enumerate(lengths)],
                           dtype=torch.float64,device=device)
        chosen=draw(torch.softmax(filtered,dim=-1),u).tolist()
        if first is None:
            first=(logits.detach().cpu().numpy(),chosen)
        for i,s in enumerate(sequences):
            if active[i]:
                s.append(chosen[i])
                active[i]=(chosen[i]!=eos and len(s)<=415)
        loops+=1
    return [s[1:] for s in sequences],first


def setup(lock, entry, device):
    model=load_model(entry,device).base
    cfg=lock["config"]
    v=(P108/cfg["files"]["vocabulary"]).resolve()
    check(v,cfg["service"]["vocabulary_sha256"])
    grammar=p16.p15.Grammar(read(v))
    return model,grammar,SchedulerConfig(**(cfg["service"]|{"checkpoint_sha256":entry["sha256"]}))


def inputs(lock, stage):
    rec=lock["panels"][stage]
    file=H/rec["request_path"]
    check(file,rec["request_sha"])
    specs=read(file)
    for r in specs:
        assert hashlib.sha256(stream(r).astype("<f8").tobytes()).hexdigest()==r["tape_sha256"]
    return specs


def cpu():
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    lock=read(M/"experiment_lock.json")
    entry=next(m for m in lock["models"] if m["training_seed"]==9301)
    model,g,c=setup(lock,entry,"cpu")
    specs=inputs(lock,"pilot")[:2]
    s=B2Unmasked(model,g,c,"cpu",trace=True)
    masked=ScopedScheduler(model,g,c,"cpu",trace=True)
    for p in specs:
        s.submit_request(p)
        masked.submit_request(p)
    s.schedule_iteration()
    masked.schedule_iteration()
    _,(dense,cs)=b0_reference(model,g,specs,steps=1)
    diff=[]
    removed=[]
    for i,p in enumerate(specs):
        k=(p["request_id"],len(p["prompt"]))
        raw=s.trace[k]
        baseline=masked.trace[k]
        assert raw[3]==tuple(range(183)) and len(baseline[3])<183
        assert np.array_equal(raw[0],baseline[0])
        assert raw[-1]==cs[i]
        diff.append(float(np.max(np.abs(raw[0]-dense[i]))))
        removed.append(183-len(baseline[3]))
    assert max(diff)<=1e-4
    assert not torch.cuda.is_initialized()
    save(M/"cpu_gate.json",dict(status="PASS",c0_c2_first_logits_bitwise=True,b0_c0_first_sample_exact=True,
         b0_dense_max_abs=max(diff),mask_changed_only_in_generated_suffix=True,prompt_sizes=[len(p["prompt"]) for p in specs],
         restricted_support_removed=removed,new_gpu_h=0))
    print("First-prefix C0 vs C2 and static dense fallback PASS",flush=True)


def run(stage):
    assert stage in ("pilot","test")
    assert socket.gethostname().split(".")[0]==os.environ["P115_HOST"] in ("compute-1","compute-2")
    assert os.environ["P115_UUID"]==os.environ["CUDA_VISIBLE_DEVICES"]
    assert read(M/"cpu_gate.json")["status"]=="PASS"
    checklist(M/"prereg.sha256")
    checklist(M/"resource_addendum.sha256")
    if stage=="test":
        assert read(M/"pilot_gate.json")["status"]=="PASS"
    lock=read(M/"experiment_lock.json")
    assert lock["status"]=="PASS"
    for p,h in lock["files"].items():
        check(Path(p),h)
    specs=inputs(lock,stage)
    out=D/stage
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    assert "H20" in torch.cuda.get_device_name()
    all_r=[]
    costs=[]
    started=time.monotonic()
    for entry in lock["models"]:
        seed=entry["training_seed"]
        chosen=[p for p in specs if p["training_seed"]==seed]
        if not chosen:
            continue
        mod_started=time.monotonic()
        model,g,cfg=setup(lock,entry,"cuda:0")
        torch.cuda.reset_peak_memory_stats()
        chunks=[]
        for start in range(0,len(chosen),208):
            batch=chosen[start:start+208]
            s=B2Unmasked(model,g,cfg,"cuda:0",trace=start==0)
            t0=time.monotonic()
            with torch.inference_mode():
                for p in batch:
                    s.submit_request(p)
                while s.active or s.waiting:
                    s.schedule_iteration()
                torch.cuda.synchronize()
            seconds=time.monotonic()-t0
            data=s.collect_metrics()
            rs=data["records"]
            assert data["request_count"]==len(batch)
            for x in rs:
                assert x["token_ids"][:len(x["prompt"])]==x["prompt"]
                assert x["terminal"] in ("EOS_FINISHED","TOKEN_LIMIT"),(x["request_id"],x["terminal"])
                x.update(record_id="C0:"+x["request_id"],policy="C0",rng_stream_id=x["request_id"])
                if x["terminal"]!="EOS_FINISHED" or x["readout_status"]!="OK":
                    x["slices"]=""
            tag=out/f"{seed}_C0_{start:04d}"
            parity=None
            trace_sha=None
            if start==0:
                assert all(v[3]==tuple(range(183)) for v in s.trace.values())
                with torch.inference_mode():
                    parity=dense_check(model,g,rs,s.trace,count=7)
                trace=list(s.trace)
                path=tag.with_suffix(".npz")
                np.savez_compressed(path,request=np.asarray([j for j,_ in trace]),position=np.asarray([j for _,j in trace]),
                                    logits=np.stack([p[0] for p in s.trace.values()]),
                                    chosen=np.asarray([p[-1] for p in s.trace.values()]))
                trace_sha=sha(path)
            save(tag.with_suffix(".json"),rs)
            emit(tag.with_name(tag.name+"_iterations.csv"),data["iterations"])
            chunks.append(dict(n=len(rs),sampling_seconds=seconds,parity=parity,trace_sha256=trace_sha,
                               token_iterations=len(data["iterations"]),
                               physical_rows=sum(y["physical_rows"] for y in data["iterations"])))
            all_r.extend(rs)
            print(stage,seed,len(all_r),f"{seconds:.3f}s",parity,flush=True)
            del s
        costs.append(dict(model=entry,requests=len(chosen),chunks=chunks,wall_s=time.monotonic()-mod_started,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        del model
    assert len(all_r)==len({p["record_id"] for p in all_r})==len(specs)
    save(out/"generated.json",all_r)
    save(out/"generation_receipt.json",dict(status="PASS",requests=len(all_r),generated_sha256=sha(out/"generated.json"),
         sampling_seconds=sum(q["sampling_seconds"] for p in costs for q in p["chunks"]),
         full_runner_wall_s=time.monotonic()-started,timings=costs,decode="C0: full vocabulary",device=os.environ["P115_UUID"]))


if __name__=="__main__":
    cpu() if sys.argv[1]=="cpu" else run(sys.argv[1])
