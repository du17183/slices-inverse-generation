"""Future-discriminator inference with a verified Bayes update and shared decoder."""
from contextlib import nullcontext
import math
import os
import subprocess
import time

import torch
from torch.nn import functional as F

from io28 import HERE,ROOT,EXP,P27,PLAN,STOI,EOS,BOS,MODES,CENTER,HALF,csv_out,read,dump,digest
from model27 import model,read_weight,unset_condition
from prefix28 import GRUHead,gaussian,norm_group,pack
from readout28 import decode_completion
from generate27 import P16
from kv import KVDecoder
from constraints import Grammar

CONFIG=read(HERE/"config/fudge_run.json")
SYSTEMS=P16.p15.SYSTEMS
INFERENCE_START=time.monotonic()


def log_mass(mean,sigma):
    a=(CENTER-HALF-mean)/sigma
    b=(CENTER+HALF-mean)/sigma
    reflect=a>0
    hi=torch.special.log_ndtr(torch.where(reflect,-a,b))
    lo=torch.special.log_ndtr(torch.where(reflect,-b,a))
    logp=hi+torch.log(-torch.expm1((lo-hi).clamp(max=-1e-12)))
    return logp.clamp(min=math.log(1e-8),max=-1e-7)


def adjusted(logits,child_logp,parent_logp,alpha):
    if alpha==0:
        return logits
    return logits+alpha*(child_logp-parent_logp)


class Guide:
    def __init__(self,lm,disc,info,alpha,mode):
        self.lm=KVDecoder(lm)
        self.d=disc
        self.info=info
        self.alpha=alpha
        self.mode=mode
        self.h=None
        self.n_calls=0
        self.candidates=0
        self.seconds=0.0

    def get_block_size(self):
        return self.lm.get_block_size()

    def event(self,h,n):
        shape=h.shape[:-1]
        mean,scale=gaussian(self.d.head(h).reshape(-1,2))
        mean=mean.reshape(shape)*self.info["train_sd"]+self.info["train_mean"]
        scale=scale.reshape(shape)*self.info["train_sd"]
        if self.mode=="bayes":
            scale=scale*self.info["calibration"][norm_group(n)]["sigma_factor"]
        return log_mass(mean,scale)

    def __call__(self,x,prop,sym):
        z=self.lm(x,prop,sym)[0]
        if not self.alpha:
            return z,None,None,None
        nt=len(STOI)
        n=x.shape[1]-1
        t=time.monotonic()
        _,self.h=self.d.rec(self.d.emb(x[:,-1:]),self.h)
        if n<CONFIG["minimum_observed_body_tokens"]:
            self.seconds+=time.monotonic()-t
            return z,None,None,None
        active=~x.eq(EOS).any(1)
        if not bool(active.any()):
            self.seconds+=time.monotonic()-t
            return z,None,None,None
        indices=torch.where(active)[0]
        start=self.h[:,indices]
        candidates=torch.arange(nt,device=x.device)[None,:].expand(len(indices),nt).reshape(-1,1)
        next_,_=self.d.rec(self.d.emb(candidates),
                          start.repeat_interleave(nt,dim=1).contiguous())
        child=self.event(next_[:,0,:].reshape(len(indices),nt,-1),n+1)
        parent=self.event(start[0],n)[:,None]
        child[:,EOS]=parent[:,0]  # no EOS-specific effect from an untrained terminal marker
        raw=z[indices,-1,:]
        if self.mode=="bayes":
            # P16 divides input logits by 0.9 before the original masks/top-k/top-p.
            changed=adjusted(raw,child,parent,self.alpha*P16.PLAN["t"])
        else:
            uncalibrated_log_odds=child-torch.log1p(-torch.exp(child))
            changed=raw+self.alpha*P16.PLAN["t"]*uncalibrated_log_odds
        z[indices,-1,:]=changed
        self.n_calls+=1
        self.candidates+=len(indices)*nt
        if x.is_cuda:
            torch.cuda.synchronize()
        self.seconds+=time.monotonic()-t
        return z,None,None,None


def unit():
    dtype=torch.float64
    logits=torch.log(torch.tensor([[.5,.2,.3]],dtype=dtype))
    probs=torch.tensor([[.3,.6,.8]],dtype=dtype)
    expected=torch.exp(logits)*probs
    den=torch.log(expected.sum(-1,keepdim=True))
    actual=torch.softmax(adjusted(logits,probs.log(),den,1),-1)
    assert torch.allclose(expected/expected.sum(1,keepdim=True),actual,atol=1e-12)
    assert torch.allclose(torch.softmax(logits+probs.log(),-1),actual,atol=1e-12)
    assert torch.equal(adjusted(logits,probs.log(),den,0),logits)
    given=torch.tensor([-300.,-10.,-1.,.0,10.,300.],dtype=dtype)
    g=log_mass(given,torch.ones_like(given))
    assert torch.isfinite(g).all() and int(g.argmax())==2
    # Exact reveal identity when the base already models the requested condition.
    conditioned=actual.log()
    assert torch.allclose(torch.softmax(adjusted(conditioned,den.expand_as(conditioned),den,1),-1),actual)
    return True


def guide_info(dev):
    d=GRUHead().eval().to(dev)
    p=read(HERE/"data/prefix_results.json")
    w=HERE/p["learned"]["D2"]["weights"]
    d.load_state_dict(read_weight(w),strict=True)
    return d,{**p["learned"]["D2"],"calibration":p["models"]["D2"]["calibration"],"weights_sha":digest(w)}


def resource(uuid,initial=False):
    a=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits"],text=True).splitlines()
    for row in a:
        value,pid=map(str.strip,row.split(","))
        if value==uuid and (initial or int(pid)!=os.getpid()):
            raise RuntimeError(f"External process on assigned H20 {uuid}")
    if time.monotonic()-INFERENCE_START>=CONFIG["deadline_gpu_s"]:
        raise TimeoutError("Single-card FUDGE pilot deadline")


@torch.inference_mode()
def run(device,smoke,uuid=None):
    unit()
    p=read(HERE/"data/prefix_results.json")
    assert read(HERE/"data/proxy_audit.json")["pass_gate"] and p["gate"]["D2"]["pass_gate"]
    base=read(HERE/"data/fudge_unconditional_base/summary.json")
    assert max(r["reasonable"] for r in base["counts"].values())>=2
    if not smoke:
        subprocess.run(["sha256sum","--quiet","-c","config/fudge_run.sha256"],cwd=HERE,check=True)
        # D2 is trained on snapshot labels, so P0 is a distinct evaluator for FUDGE.
        # The CHGNet gate belongs to P0-driven MBR, where P0 is used for selection.
        assert read(HERE/"data/fudge_cpu_smoke/summary.json")["passed"]
        assert read(HERE/"data/fudge_cpu_smoke/evaluation_receipt.json")["engineering_pass"]
        resource(uuid,initial=True)
        assert os.environ["CUDA_VISIBLE_DEVICES"]==uuid and torch.cuda.device_count()==1
        assert "GPU-"+str(torch.cuda.get_device_properties(0).uuid)==uuid
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    P16.p15.DEVICE=device
    grammar=Grammar(STOI)
    disc,info=guide_info(device)
    frozen=P27/"runs/42/pretrain/model.pt"
    assert p["frozen_backbone_sha"]==digest(frozen)
    comparative=EXP/"baseline_eform_seed42/baseline.pt"
    pool=HERE/"data"/("fudge_cpu_smoke" if smoke else "fudge_gpu")
    pool.mkdir()
    results=[]
    times=[]
    setup={}
    capacity=CONFIG["cpu_smoke_requests_per_cell"] if smoke else CONFIG["group_size"]
    blocks=1 if smoke else CONFIG["blocks"]
    names=("F0","F1_a1") if smoke else tuple(CONFIG["arms"])
    timing=time.monotonic()
    for name in names:
        alpha,variant=CONFIG["arms"][name]
        w=comparative if variant=="conditional" else frozen
        m=model().eval().to(device)
        m.load_state_dict(read_weight(w),strict=True)
        setup[name]=dict(source=str(w.relative_to(ROOT)),weight_sha=digest(w),label_free=variant!="conditional")
        with nullcontext() if variant=="conditional" else unset_condition(m):
            for b in range(blocks):
                rng=CONFIG["sampling_seed"]+(100 if smoke else 0)+b
                for mode in MODES:
                    if uuid:
                        resource(uuid)
                    cases=[dict(candidate_id=b*capacity+i,condition={"formation_energy_per_atom":CENTER},
                         target_system=SYSTEMS[i%len(SYSTEMS)]) for i in range(capacity)]
                    wrap=Guide(m,disc,info,alpha,variant)
                    start=time.monotonic()
                    token,receipt=P16.decode(wrap,grammar,cases,rng,mode)
                    dt=time.monotonic()-start
                    if smoke and name=="F0":
                        a,_=P16.decode(KVDecoder(m),grammar,cases,rng,mode)
                        assert a==token
                    times.append(dict(arm=name,decoder=mode,block=b,cpu_or_gpu_wall_s=dt,
                                      discriminator_scored=wrap.candidates,discriminator_path_seconds=wrap.seconds,
                                      scored_levels=wrap.n_calls))
                    for case,ids,rec in zip(cases,token,receipt,strict=True):
                        r=P16.p15.readout(case,grammar.itos,ids,mode,rec,rng)
                        body,end,st=decode_completion(ids)
                        row=dict(**r,sample_id=f"{name}:{mode}:{r['candidate_id']}",model_arm=name,readout_status=st,
                                 decode_this=True,phase=b,checkpoint_sha256=setup[name]["weight_sha"])
                        row["slices"]=body or ""
                        results.append(row)
                    print("FUDGE",name,mode,b,len(token),round(dt,4),flush=True)
    assert len({r["sample_id"] for r in results})==len(results)
    dump(pool/"raw_samples.json",results)
    csv_out(pool/"timing.csv",times)
    dump(pool/"summary.json",dict(passed=True,request_count=len(results),device=device,real_uuid=uuid,architectures=setup,
         discriminator_sha=info["weights_sha"],wall_s=time.monotonic()-timing,reported_sampling_seed=CONFIG["sampling_seed"],
         alpha0_exact_cache_reference=smoke,method="bias-only P27 model plus calibrated time-conditioned Gaussian event ratio"))
    print("FUDGE inference stage finished",len(results),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--gpu-uuid")
    a=p.parse_args()
    run("cuda:0" if a.gpu_uuid else "cpu",smoke=not a.gpu_uuid,uuid=a.gpu_uuid)
