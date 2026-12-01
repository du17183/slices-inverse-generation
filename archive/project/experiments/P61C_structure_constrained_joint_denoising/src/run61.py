"""Fresh paired requests; live budget frontiers use completed blocks only."""
import argparse
from collections import Counter, defaultdict
import math
import os
import socket
import time
import traceback
import warnings

import torch

from common61 import D_CKPT,D_SHA,A_CKPT,A_SHA,H,E,ROOT,dump,load,seed,digest
from data60 import BOS,EOS,PAD,MASK,G,MANIFEST
from edit60 import choose,inspect_edit,replay
from joint61 import layout,sample
from audit61 import verdict
from generate60 import frozen_ar,clock,read_seq
from pipeline30 import Pipeline,choose_cpus
from train60 import config_model,TARGET_MEAN,TARGET_SCALE
from reference61 import Reference,Compare,table

P=load("configs/experiment.json")
ARMS=("A0","A1","A2","A3","A4","A5")


def create_rosters():
    val=table(MANIFEST/"A_val.csv")
    ordered=sorted(val,key=lambda r:seed("roster-exclusive",r["Group_ID"]))
    offset=0
    for phase,n in (("smoke",32),("dev",64),("main",500)):
        lab=ordered[offset:offset+math.ceil(n/4)]
        offset+=len(lab)
        assert len(lab)==math.ceil(n/4)
        rows=[]
        for i in range(n):
            r=lab[i//4]
            key=f"P61C-{phase}-{i:04d}"
            rows.append(dict(candidate_id=i,request_id=key,crystal_group=r["Group_ID"],target_system=r["Crystal_System"].lower(),
                condition={"formation_energy_per_atom":P["target"]},mask_seed=seed("B3",key),
                noise_seed_block=seed("reverse",phase,i//P["batch"]),
                baseline_seed_block=__import__("common60").seed(f"P61C_{phase}",i//P["batch"],"paired")%(2**32),
                independent_seed_block=__import__("common60").seed(f"P61C_{phase}",i//P["batch"],"independent")%(2**32)))
        dump(f"manifests/{phase}_requests.json",rows)
    assert offset==149


def check_resource(stage):
    assert socket.gethostname().split(".")[0]=="compute-2"
    assert os.environ.get("P61_CARD") in ("0","5")
    assert os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-")
    assert torch.cuda.get_device_name(0)=="NVIDIA H20"
    assert not (H/"STOP").exists()
    assert digest(D_CKPT)==D_SHA and digest(A_CKPT)==A_SHA
    keys=load("manifests/input_lock.json")
    for file,d in keys.items():
        assert digest(H/file)==d,file
    if stage=="main":
        p=load("configs/formal_lock.json")
        assert digest(H/"reports/P61C_preregistered_analysis.md")==p["prereg_sha256"]
    print(dict(stage=stage,pid=os.getpid(),physical=os.environ["P61_CARD"],logical=0,checkpoint=D_SHA),flush=True)


def get_ar(base,rows,stage,block,k):
    mode={"base":"B0","A0":"B1","C0":"C0"}[k]
    start=time.process_time()
    records,cost=frozen_ar(base,rows,"P61C_"+stage,block,mode)
    cpu=time.process_time()-start
    for row,req in zip(records,rows,strict=True):
        row.update(arm=k,phase=stage,sample_id=f"{stage}:{k}:{row['candidate_id']:04}",
                   timings={"generation_cpu_s_for_block":cpu},model_source=A_SHA)
        assert row["action_rng"]==req["independent_seed_block" if k=="A0" else "baseline_seed_block"]
    cost["generation_cpu_s"]=cpu
    return records,cost


def preparation(rows,base):
    groups={}
    reasons={}
    for r,initial in zip(rows,base,strict=True):
        i=r["candidate_id"]
        try:
            inp=read_seq(initial)
            e=replay(inp)
            m=choose(e,r["mask_seed"],P["mask_ratio"])["B3"]
            groups[i]=(inp,m.slots,layout(inp))
        except (KeyError,AssertionError,ValueError) as x:
            reasons[i]=str(x)
    return groups,reasons


def get_edit(m,rows,b0,stage,block,arm,prepared,masks_cpu=0.):
    start=time.process_time()
    groups,fail=prepared
    size=max((len(v[0]) for v in groups.values()),default=0)
    weight={}; traces={}; failures={}
    cost=dict(wall_s=0.,device_span_s=0.,forward=0,extra_forward=0,slots=0,constraint_host_s=0.)
    parse_cpu=0.
    if size:
        device=next(m.parameters()).device
        orig=torch.tensor([a+[PAD]*(size-len(a)) for a,_,unused in groups.values()],device=device)
        known=torch.zeros_like(orig,dtype=torch.bool)
        lays=[]
        for j,(_,slots,meta) in enumerate(groups.values()):
            known[j,list(slots)]=True
            lays.append(meta)
        cond=torch.full((len(orig),),(P["target"]-TARGET_MEAN)/TARGET_SCALE,device=device)
        def work():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                return sample(m,orig,known,lays,arm,P["step_count"],cond,rows[0]["noise_seed_block"])
        (out,tr,err,t),clk=clock(work)
        assert torch.equal(out[~known],orig[~known])
        if any(reason is None for reason in err):
            for j,state in enumerate(err):
                if state is None:
                    assert not bool((out[j]==MASK).any())
        weight=dict(zip(groups,out.tolist(),strict=True))
        traces=dict(zip(groups,tr,strict=True))
        failures=dict(zip(groups,err,strict=True))
        cost.update(**clk,forward=P["step_count"],slots=orig.numel()*P["step_count"],constraint_host_s=t)
    final=[]
    for req,initial in zip(rows,b0,strict=True):
        j=req["candidate_id"]
        r={**initial,**req,"arm":arm,"sample_id":f"{stage}:{arm}:{j:04}","phase":stage,
          "fixed_token_ok":None,"policy_mask_slots":[],"structure_changes":None,"checkpoint_sha":D_SHA,
          "editor_forward_count":P["step_count"] if j in weight else 0,"joint_trace":traces.get(j,[]),
          "initial_sample_id":initial["sample_id"],"editor_failure":fail.get(j) or failures.get(j)}
        if j not in weight or failures[j]:
            r.update(readout_status="NO_LOCAL_JOINT_SUPPORT" if j in weight else "INITIAL_NOT_EDITABLE",
                     slices="",token_ids=weight.get(j,[]),first_eos=None,dead_step=None,eos_prefix_legal=False,
                     fixed_token_ok=True if j in weight else None,policy_mask_slots=groups[j][1] if j in groups else [])
            final.append(r)
            continue
        raw,slots,meta=groups[j]
        edited=weight[j][:len(raw)]
        assert len(edited)==len(raw) and edited[-1]==raw[-1]==EOS
        assert all(a==b or i in slots for i,(a,b) in enumerate(zip(raw,edited)))
        strict=verdict(edited[1:])
        okay=strict["cause"]=="C2_PASS"
        if okay:
            inspect_edit(raw,edited,__import__("edit60").EditMask(slots,()))
        r.update(readout_status="OK" if okay else strict["cause"],
          slices=" ".join(G.itos[w] for w in edited[1:-1]) if okay else "",
          token_ids=edited[1:]+[EOS]*(416-len(edited)),first_eos=len(edited)-2,
          dead_step=None,eos_prefix_legal=okay,fixed_token_ok=True,policy_mask_slots=slots,
          structure_changes=edited!=raw,first_failure=strict if not okay else None,
          node_count=meta.n)
        final.append(r)
    cost["generation_cpu_s"]=time.process_time()-start+masks_cpu
    return final,cost


def cpu_cache():
    import shutil
    for idx,h in (("S","19ace91e7fc1a2eaf457628db25b32935948b5fe29ea28f516e81bf531660c0b"),
                  ("L","d5471e528161b67b74391917e190aefcac87b4dc8650eb7b2af4ec56aa6bd04e")):
        name=f"NequIP-OAM-{idx}-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth"
        file=H/".runtime/models"/name
        if not file.exists():
            shutil.copyfile(ROOT/"runtime/cache/slices_nequip"/name,file)
        assert digest(file)==h


def enqueue_and_collect(stage,block,items,pool):
    for arm,(rows,times) in items.items():
        for r in rows:
            # Keep the precise generation trace in generation/, avoiding large
            # in-process duplication and float lists in reconstruct workers.
            clean={k:v for k,v in r.items() if k!="joint_trace"}
            pool.send(H/f"reconstruction/{stage}/{arm}_{block:03}",clean)
    results=defaultdict(list)
    for r in pool.drain():
        results[r["arm"]].append(r)
    return {k:sorted(v,key=lambda r:r["candidate_id"]) for k,v in results.items()}


def treasury(limits):
    return {arm:{str(f):dict(open=True,spent=[0.,0.,0.],accepted=[],overshoot=None,
                             cap=[g*f for g in limits]) for f in P["budget_fractions"]} for arm in ARMS}


def charge(bank,block,cost):
    before={scale:value["open"] for scale,value in bank.items()}
    for f,item in bank.items():
        if not item["open"]:
            continue
        new=[a+b for a,b in zip(item["spent"],cost)]
        item["spent"]=new
        if any(x>t for x,t in zip(new,item["cap"])):
            item["open"]=False
            item["overshoot"]=dict(block=block,extra=[max(0,x-t) for x,t in zip(new,item["cap"])],cost=cost)
        else:
            item["accepted"].append(block)
    return before


@torch.inference_mode()
def run(stage):
    warnings.filterwarnings("ignore",module="pymatgen")
    check_resource(stage)
    from arch46 import Replica
    from model27 import read_weight
    c=torch.device("cuda:0")
    m=config_model(c).eval()
    m.load_state_dict(torch.load(D_CKPT,map_location=c,weights_only=True),strict=True)
    ar=Replica("M3",42).eval()
    ar.load_state_dict(read_weight(A_CKPT),strict=True)
    ar.cuda()
    rows=load(f"manifests/{stage}_requests.json")
    plan=load("configs/formal_lock.json") if stage=="main" else None
    if plan:
        rows=rows[:plan["n"]]
        check=treasury(plan["caps"])
    else:
        check=None
    for part in ("generation","reconstruction"):
        (H/part/stage).mkdir(exist_ok=False)
    cpu_cache()
    cpus=choose_cpus(P["cpu_offset"],P["workers"])
    assert len(cpus)==P["workers"]
    ref=Reference()
    match=Compare(ref)
    ledgers={k:[] for k in ("base",*ARMS)}
    counts=Counter()
    pool=Pipeline(H/f"reconstruction/{stage}/scratch",len(cpus),len(cpus)*4,cpus)
    started=time.monotonic()
    initial=[]
    basebank={}
    try:
        blocks=[rows[i:i+P["batch"]] for i in range(0,len(rows),P["batch"])]
        with ar.deployment() as model:
            warm_budget=[]
            # Base is emitted once. Matcher state is copied before any later-arm candidates.
            for b,chunk in enumerate(blocks):
                if (H/"STOP").exists():
                    raise RuntimeError("P61C user stop")
                base=get_ar(model,chunk,stage,b,"base")
                warm_budget.append(base)
                dump(f"generation/{stage}/base_{b:03}.json",base)
                # Bounded block pipeline, two chunks for the common pool only.
                if len(warm_budget)==2 or b==len(blocks)-1:
                    off=b-len(warm_budget)+1
                    for j,run in enumerate(warm_budget,off):
                        for row in run[0]:
                            pool.send(H/f"reconstruction/{stage}/base_{j:03}",row)
                    done=pool.drain()
                    for j,record in enumerate(warm_budget,off):
                        rr=sorted([r for r in done if r["block"]==j],key=lambda r:r["candidate_id"])
                        ref.prepare({r["composition"] for r in rr if r["reasonable"]})
                        mt=match.assign(rr,basebank)
                        costs={**record[1], "parse_reconstruct_cpu_s":sum(r["worker_cpu_s"] for r in rr),"match_cpu_s":mt}
                        ledgers["base"].append(costs)
                        dump(f"reconstruction/{stage}/score_base_{j:03}.json",rr)
                        initial.append(record[0])
                    warm_budget=[]
            banks={arm:{k:list(v) for k,v in basebank.items()} for arm in ARMS}
            for b,chunk in enumerate(blocks):
                if (H/"STOP").exists():
                    raise RuntimeError("P61C user stop")
                clock0=time.process_time()
                prep=preparation(chunk,initial[b])
                mask_s=time.process_time()-clock0
                votes={}
                if check:
                    votes={a:{f:x["open"] for f,x in check[a].items()} for a in ARMS}
                    dump(f"generation/{stage}/dispatch_{b:03}.json",votes)
                output={}
                order=ARMS[b%len(ARMS):]+ARMS[:b%len(ARMS)]
                for a in order:
                    output[a]=(get_ar(model,chunk,stage,b,a) if a=="A0" else
                               get_edit(m,chunk,initial[b],stage,b,a,prep,mask_s))
                if stage=="smoke":
                    output["C0"]=get_ar(model,chunk,stage,b,"C0")
                    c0prep=preparation(chunk,output["C0"][0])
                    ed,co=get_edit(m,chunk,output["C0"][0],stage,b,"A5",c0prep)
                    for r in ed:
                        r["arm"]="C0_A5"
                        r["sample_id"]=r["sample_id"].replace(":A5:",":C0_A5:")
                    output["C0_A5"]=(ed,co)
                dump(f"generation/{stage}/block_{b:03}.json",output)
                done=enqueue_and_collect(stage,b,output,pool)
                print_roll={}
                for a,rr in done.items():
                    ref.prepare({r["composition"] for r in rr if r["reasonable"]})
                    mt=match.assign(rr,banks.setdefault(a,{}))
                    cost={**output[a][1],"parse_reconstruct_cpu_s":sum(r["worker_cpu_s"] for r in rr),"match_cpu_s":mt}
                    costs=[cost["device_span_s"],cost["generation_cpu_s"]+cost["parse_reconstruct_cpu_s"],mt]
                    if check and a in check:
                        assert charge(check[a],b,costs)==votes[a]
                    ledgers.setdefault(a,[]).append(cost)
                    counts[a]+=len(rr)
                    print_roll[a]=sum(r["reasonable"] for r in rr)
                    dump(f"reconstruction/{stage}/score_{a}_{b:03}.json",rr)
                dump(f"metrics/{stage}_progress.json",dict(costs=ledgers,budget=check,blocks=b+1,counts=counts))
                print(b,print_roll,flush=True)
    finally:
        pool.close()
    assert all(counts[a]==len(rows) for a in ARMS)
    dump(f"metrics/{stage}_receipt.json",dict(status="PASS",n=len(rows),arm_counts=counts,
          gpu_lease_inner_s=time.monotonic()-started,peak_vram=torch.cuda.max_memory_allocated(),
          cpu_workers=len(cpus),cpus=cpus,ref_totals=[ref.old,ref.new],ref_errors=ref.error,
          weights=dict(mdlm=D_SHA,mattergpt=A_SHA),budget=check))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("roster","smoke","dev","main"))
    a=p.parse_args().stage
    if a=="roster":
        create_rosters()
    else:
        run(a)
