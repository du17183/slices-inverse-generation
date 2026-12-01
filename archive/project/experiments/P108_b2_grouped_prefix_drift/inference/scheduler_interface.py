"""P107 B2 made available as a step-wise service. Engine pieces come from the sealed P107."""
from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import continuous_batching
from benchmark import draw, tensor_inputs, p16, WIDTH
from kv import KVDecoder
from kv_cache_compaction import SlotKV
from mask30 import Masks, Prefix
from readout28 import decode_completion
from request_state_manager import Request, SlotRegistry, Status, stream, WINDOW
from common108 import sha, stable

TERMINAL_ERRORS = {Status.CANCELLED,Status.TIMEOUT,Status.ERROR,Status.NUMERIC}

@dataclass(frozen=True)
class SchedulerConfig:
    scheduler: str="B2"
    checkpoint_sha256: str=""
    vocabulary_sha256: str=""
    c2_source_sha256: str=""
    precision: str="float32"

    def __post_init__(self):
        if self.scheduler not in {"B0","B2"}:
            raise ValueError("Only the P107 B0/B2 paired policies are supported")
        for value in (self.checkpoint_sha256,self.vocabulary_sha256,self.c2_source_sha256):
            if len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Complete locked identity is required")
        if self.precision!="float32":
            raise ValueError("Frozen precision is float32")

class Scheduler:
    """Single-thread coordinator; callers serialize admission, step, checkpoint and restore."""
    def __init__(self, model, grammar, config, device="cpu", *, trace=False):
        if model.training:
            raise ValueError("An eval-mode frozen main-head model is required")
        self.model,self.g,self.config=model,grammar,config
        self.device=torch.device(device)
        self.trace_enabled=trace
        self.bos,self.eos=grammar.stoi[">"],grammar.stoi["<"]
        self.jobs={}
        self.active=[]
        self.waiting=deque()
        self.uniforms={}
        self.registry=SlotRegistry(WIDTH)
        self.masks=Masks(grammar)
        self.cache=None
        self.dense_input=None
        self.dense_prop=None
        self.dense_sym=None
        self.iteration=0
        self.origin=time.perf_counter()
        self.metrics=[]
        self.trace={}
        self.arrivals={}
        self.fatal_error=None

    def elapsed(self):
        return time.perf_counter()-self.origin

    def submit_request(self,spec):
        if self.fatal_error is not None:raise RuntimeError("Scheduler aborted")
        spec=json.loads(stable(spec))
        identifier=spec["request_id"]
        if not isinstance(identifier,str) or not identifier or identifier in self.jobs:
            raise ValueError("Missing/duplicate Request ID")
        if spec["target_system"] not in p16.p15.SYSTEMS or not isinstance(spec["rng"],int) or spec["rng"]<0:
            raise ValueError("Unrecognized system or RNG")
        if set(spec["condition"])!={"formation_energy_per_atom"}:
            raise ValueError("Frozen main-head condition schema")
        if type(spec["candidate_id"]) is not int or spec["candidate_id"]<0:
            raise ValueError("Valid immutable candidate index required")
        for field,wanted in (("temperature",.9),("top_k",50),("top_p",.9),("window",415)):
            if field in spec and spec[field]!=wanted:raise ValueError(f"Frozen {field} mismatch")
        if "checkpoint_sha" in spec and spec["checkpoint_sha"]!=self.config.checkpoint_sha256:
            raise ValueError("Request checkpoint mismatch")
        job=Request(spec,Prefix(self.g))
        self.jobs[identifier]=job
        self.waiting.append(job)
        self.arrivals[identifier]=self.elapsed()
        self.uniforms[identifier]=stream(spec)

    def finish_request(self,identifier,status,reason=None):
        job=self.jobs[identifier]
        if status not in TERMINAL_ERRORS:
            raise ValueError("External caller cannot force a normal EOS/limit/closure")
        job.finish(status,self.elapsed(),reason)

    def cancel_request(self,identifier):
        self.finish_request(identifier,Status.CANCELLED,"client cancellation")

    def release_kv_cache(self,identifier):
        job=self.jobs[identifier]
        if job.status in {Status.ACTIVE,Status.QUEUED}:
            raise ValueError("Active or queued slot cannot be released")
        if job.slot is None:return
        if self.config.scheduler=="B0" and self.cache.index!=WINDOW:
            raise ValueError("Frozen static rows are held to the cohort boundary")
        self.registry.release(job)

    def compact_active_rows(self):
        self.waiting=deque(r for r in self.waiting if r.status is Status.QUEUED)
        if self.config.scheduler=="B2":
            for r in self.active:
                if r.status is not Status.ACTIVE:self.release_kv_cache(r.identity)
            self.active=[r for r in self.active if r.status is Status.ACTIVE]
        return tuple(r.identity for r in self.active if r.status is Status.ACTIVE)

    def update_request_state(self,job,token,legal,finite,now):
        if job.status is not Status.ACTIVE:
            return
        job.last_iteration=self.iteration
        if not finite:
            job.finish(Status.NUMERIC,now,"non-finite scores")
            return
        if (legal and token not in legal) or (not legal and token!=self.eos):
            raise ValueError("Sampler returned token outside the frozen support")
        job.generated.append(token)
        if job.first_token is None:job.first_token=now
        if not legal:
            job.finish(Status.C2,now,"frozen empty-support EOS sentinel")
        else:
            job.prefix.append(self.g.itos[token])
            if token==self.eos:job.finish(Status.EOS,now)
            elif job.position==WINDOW:job.finish(Status.LIMIT,now,"fixed 415-token window")

    @torch.inference_mode()
    def schedule_iteration(self):
        if self.fatal_error is not None:raise RuntimeError("Scheduler aborted")
        try:
            return self._step()
        except Exception as exc:
            self.fatal_error=repr(exc)
            for r in self.jobs.values():
                if r.status in {Status.QUEUED,Status.ACTIVE}:r.finish(Status.ERROR,self.elapsed(),self.fatal_error)
                r.slot=None
            self.active.clear()
            self.waiting.clear()
            self.registry=SlotRegistry(WIDTH)
            self.cache=self.dense_input=self.dense_prop=self.dense_sym=None
            raise

    def _step(self):
        begin=self.elapsed()
        self.compact_active_rows()
        is_static=self.config.scheduler=="B0"
        if is_static:
            if not self.active and self.waiting:
                self.cache=KVDecoder(self.model)
                fresh=continuous_batching.claim(self.waiting,[],WIDTH)
            else:fresh=[]
        else:
            if self.cache is None and self.waiting:self.cache=SlotKV(self.model,WIDTH)
            fresh=continuous_batching.claim(self.waiting,self.active,WIDTH-len(self.active))
        for r in fresh:
            r.enter(self.registry.acquire(r),self.iteration,self.elapsed())
            self.active.append(r)
        if not self.active:return ()
        self.registry.verify(self.active)
        if fresh:
            p,s=tensor_inputs([r.spec for r in fresh],self.g,self.device)
        if is_static:
            selected=list(self.active)
            positions=[self.cache.index]*len(selected)
            if fresh:
                self.dense_input=torch.full((len(selected),1),self.bos,dtype=torch.long,device=self.device)
                self.dense_prop,self.dense_sym=p,s
            prefill_started=self.elapsed()
            logits=self.cache(self.dense_input,self.dense_prop,self.dense_sym)[0][:,-1,:]
            if fresh:
                if self.device.type=="cuda":torch.cuda.synchronize(self.device)
                for r in fresh:r.prefill_s=self.elapsed()-prefill_started
        else:
            if fresh:
                prefill_started=self.elapsed()
                self.cache.prefill([r.slot for r in fresh],p,s)
                if self.device.type=="cuda":torch.cuda.synchronize(self.device)
                for r in fresh:r.prefill_s=self.elapsed()-prefill_started
            selected=continuous_batching.choose(self.active,WIDTH,self.iteration)
            positions=[r.position for r in selected]
            x=torch.tensor([[r.generated[-1] if r.position else self.bos] for r in selected],device=self.device)
            logits=self.cache.decode([r.slot for r in selected],positions,x)[:,-1,:]
        self.registry.verify(selected)
        live=[r.status is Status.ACTIVE for r in selected]
        legal=[tuple(sorted(self.masks.allowed_ids(r.prefix,WINDOW-j))) if was_active else (self.eos,)
               for r,j,was_active in zip(selected,positions,live,strict=True)]
        gate=torch.zeros((len(selected),len(self.g.stoi)),dtype=torch.bool)
        for i,support in enumerate(legal):
            gate[i,list(support or (self.eos,))]=True
        z=logits/.9
        filtered=p16.p15.filtered(z.masked_fill(~gate.to(self.device),-torch.inf),50,.9)
        probs=torch.softmax(filtered,dim=-1)
        uniforms=torch.as_tensor(np.asarray([self.uniforms[r.identity][j] for r,j in zip(selected,positions,strict=True)]),
                                dtype=torch.float64,device=self.device)
        choices=draw(probs,uniforms)
        finite=(torch.isfinite(logits).all(-1)&torch.isfinite(probs).all(-1)).tolist()
        tokens=choices.tolist()
        if self.trace_enabled:
            z_cpu=logits.cpu().numpy()
            p_cpu=probs.cpu().numpy()
            f_cpu=torch.isfinite(filtered).cpu().numpy()
        now=self.elapsed()
        for i,r in enumerate(selected):
            if self.trace_enabled and live[i]:
                self.trace[(r.identity,positions[i])]=(z_cpu[i].copy(),f_cpu[i].copy(),p_cpu[i].copy(),legal[i],tokens[i])
            self.update_request_state(r,tokens[i],legal[i],finite[i],now)
        if is_static:
            self.dense_input=torch.cat((self.dense_input,choices[:,None]),dim=1)
            if self.cache.index==WINDOW:
                if any(r.status is Status.ACTIVE for r in self.active):
                    raise RuntimeError("Unexpected live row at static cap")
                for r in self.active:self.release_kv_cache(r.identity)
                self.active=[]
        else:self.compact_active_rows()
        kv_bytes=sum(x.numel()*x.element_size() for buffers in self.cache.storage.values() for x in buffers)
        self.metrics.append(dict(iteration=self.iteration,prefill_rows=len(fresh),physical_rows=len(selected),active_rows=sum(live),
             post_terminal_rows=len(live)-sum(live),elapsed_s=self.elapsed()-begin,kv_bytes=kv_bytes))
        self.iteration+=1
        return tuple(r.identity for r in selected if r.status is not Status.ACTIVE)

    def collect_metrics(self):
        return {"request_count":len(self.jobs),"iterations":[dict(x) for x in self.metrics],"records":self.records()}

    def records(self):
        output=[]
        for r in self.jobs.values():
            tokens=r.generated+[self.eos]*(WINDOW-r.position) if r.status in {Status.EOS,Status.C2} else list(r.generated)
            if r.status in {Status.EOS,Status.C2,Status.LIMIT}:
                body,eos,readout=decode_completion(tokens)
            else:body,eos,readout="",None,r.status.value
            a=self.arrivals[r.identity]
            output.append(r.spec|dict(token_ids=tokens,first_eos=eos,slices=body or "",terminal=r.status.value,readout_status=readout,
                logical_tokens=r.position,reason=r.diagnostic,arrival_s=a,prefill_s=r.prefill_s,
                wait_s=r.first_service-a if r.first_service is not None else None,ttft_s=r.first_token-a if r.first_token is not None else None,
                completion_s=r.ended-a if r.ended is not None else None))
        return output

    def _snapshot_cache(self):
        if self.cache is None or not self.cache.storage:return {}
        # Copy only observed ranges. Static KVDecoder reserves uninitialized tails.
        if self.config.scheduler=="B0":
            if not self.active:return {}
            ranges=[(i,self.cache.index+1) for i in range(len(self.active))]
        else:ranges=[(r.slot,r.position+1) for r in self.active]
        return {k:dict(active=ranges,shape=list(v[0].shape),
                    rows=[(slot,[t[slot,:,:length].detach().cpu().clone() for t in v]) for slot,length in ranges])
                for k,v in self.cache.storage.items()}

    def checkpoint(self,path):
        if self.fatal_error is not None:raise RuntimeError("Aborted scheduler state cannot be continued")
        def portable(r):
            return {k:(v.value if isinstance(v,Status) else v) for k,v in vars(r).items() if k!="prefix"}
        data=dict(format="P108-v1",config=asdict(self.config),jobs=[portable(r) for r in self.jobs.values()],
             active=[r.identity for r in self.active],waiting=[r.identity for r in self.waiting],owners=self.registry.owners,
             iterations=self.iteration,metrics=self.metrics,arrivals=self.arrivals,elapsed=self.elapsed(),cache=self._snapshot_cache(),
             native_index=self.cache.index if isinstance(self.cache,KVDecoder) else None,
             native_inputs=[x.detach().cpu() if x is not None and self.active and self.config.scheduler=="B0" else None
                            for x in (self.dense_input,self.dense_prop,self.dense_sym)])
        path=Path(path)
        tmp=path.with_name(path.name+".tmp")
        with tmp.open("xb") as h:
            torch.save(data,h)
            h.flush()
            os.fsync(h.fileno())
        os.replace(tmp,path)
        return sha(path)

    @classmethod
    @torch.inference_mode()
    def restore(cls,path,expected_sha,model,grammar,config,device="cpu", *, trace=False):
        with Path(path).open("rb") as h:
            check=hashlib.sha256()
            for block in iter(lambda:h.read(1<<20),b""):check.update(block)
            if check.hexdigest()!=expected_sha:raise ValueError("Checkpoint bytes do not match committed SHA")
            h.seek(0)
            data=torch.load(h,weights_only=True,map_location="cpu")
        if data["format"]!="P108-v1" or data["config"]!=asdict(config):
            raise ValueError("Scheduler/checkpoint identity mismatch")
        service=cls(model,grammar,config,device,trace=trace)
        for state in data["jobs"]:
            service.submit_request(state["spec"])
            r=service.jobs[state["spec"]["request_id"]]
            for k,v in state.items():
                if k!="spec":setattr(r,k,Status(v) if k=="status" else v)
            tokens=r.generated[:-1] if r.status is Status.C2 else r.generated
            for t in tokens:r.prefix.append(grammar.itos[t])
        service.active=[service.jobs[k] for k in data["active"]]
        service.waiting=deque(service.jobs[k] for k in data["waiting"])
        service.registry.owners=data["owners"]
        service.registry.verify(service.active)
        service.iteration=data["iterations"]
        service.metrics=data["metrics"]
        service.origin=time.perf_counter()-data["elapsed"]
        service.arrivals=data["arrivals"]
        if service.active:
            if config.scheduler=="B0":
                service.cache=KVDecoder(model)
                service.cache.index=data["native_index"]
                service.cache.extension=False
                service.dense_input,service.dense_prop,service.dense_sym=[x.to(device) for x in data["native_inputs"]]
            else:service.cache=SlotKV(model,WIDTH)
            expected={(b,i) for b,ls in enumerate((model.blocks_1,model.blocks_2)) for i in range(1,len(ls)+1)}
            if set(data["cache"])!=expected:raise ValueError("Missing cache layer identity")
            for key,entries in data["cache"].items():
                shape=entries["shape"]
                buffers=tuple(torch.zeros(shape,dtype=torch.float32,device=device) for _ in range(2))
                for slot,parts in entries["rows"]:
                    for buf,value in zip(buffers,parts,strict=True):
                        buf[slot,:,:value.shape[1]].copy_(value.to(device))
                service.cache.storage[key]=buffers
        return service

