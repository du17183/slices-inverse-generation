"""Frozen C2 sampling under a request-private RNG, plus original B0 diagnostic."""
import argparse
from collections import deque
import hashlib
import os
import random
import socket
import time

import numpy as np
import torch

from common107 import *
from request_state_manager import Request, SlotRegistry, Status, WINDOW, stream
from active_row_compaction import active_rows
import continuous_batching as continuous
import c2_aware_scheduler as c2
from kv import KVDecoder
from kv_cache_compaction import SlotKV, compact_cache
from mask30 import Masks, Prefix
from readout28 import decode_completion
from sample30 import p16

WIDTH = 20
RESIDENT = {"B1":20, "B2":20, "B2-resident":32, "B3":32, "B3-noC2":32}
ARMS = ("B0","B1","B2","B3")
OTHER = ("B2-resident","B3-noC2")
TIMEOUT = 90.0

def tensor_inputs(specs, grammar, device):
    values=torch.tensor([[float(x["condition"]["formation_energy_per_atom"])] for x in specs],device=device,dtype=torch.float32)
    systems=p16.p15.SYSTEMS
    lattice=torch.eye(len(systems),device=device)[[systems.index(x["target_system"]) for x in specs]]
    return values,lattice

def draw(probs, uniforms):
    # Scale into the actually represented mass to avoid trailing zero bins.
    cumulative=probs.to(torch.float64).cumsum(-1)
    selected=(cumulative<=uniforms[:,None]*cumulative[:,-1:]).sum(-1)
    return selected.clamp_max(probs.shape[-1]-1)

def run_phase(name, specs, model, g, device, *, trace=False, faults=None):
    assert name in (*ARMS,*OTHER)
    started=time.perf_counter()
    gpu=device.type=="cuda"
    if gpu:
        torch.cuda.synchronize()
        start_event=torch.cuda.Event(enable_timing=True)
        last_event=torch.cuda.Event(enable_timing=True)
        start_event.record()
        torch.cuda.reset_peak_memory_stats()
    wall0=time.perf_counter()
    waiting=deque(Request(s,Prefix(g)) for s in specs)
    owner={r.identity:r for r in waiting}
    assert len(waiting)==len(owner)
    all_requests=list(waiting)
    row_index={r.identity:i for i,r in enumerate(waiting)}
    uniforms=torch.as_tensor(np.asarray([stream(s) for s in specs]),device=device,dtype=torch.float64)
    prop,sym=tensor_inputs(specs,g,device)
    masks=Masks(g)
    bos,eos=g.stoi[">"],g.stoi["<"]
    iterations=[]
    traces={}
    prefill_segments=[]
    faults=faults or {}
    active=[]
    iteration=0
    dead_original_rows=0
    scheduler_cpu_s=0.
    cache_copy_bytes=0
    max_kv=0
    cache=None
    base=name=="B0"
    compact=name=="B1"
    dense=base or compact
    cap=WIDTH if dense else RESIDENT[name]
    registry=SlotRegistry(cap)
    dense_input=None

    while waiting or active:
        begin=time.perf_counter()
        if begin-wall0>TIMEOUT*max(1,len(specs)//WIDTH):
            raise TimeoutError("P107 benchmark window expired before all admitted requests terminated")
        if dense:
            if not active:
                cache=KVDecoder(model)
                fresh=continuous.claim(waiting,[],WIDTH)
            else:
                fresh=[]
        else:
            if cache is None:cache=SlotKV(model,cap)
            fresh=continuous.claim(waiting,active,cap-len(active))

        t_sched=time.perf_counter()
        for r in fresh:
            r.enter(registry.acquire(r),iteration,t_sched-wall0)
            active.append(r)
        real=active_rows(active)
        if faults:
            for r in real:
                if faults.get((r.identity,r.position)) in (Status.TIMEOUT,Status.CANCELLED,Status.ERROR):
                    r.finish(faults[(r.identity,r.position)],time.perf_counter()-wall0,"injected")
            real=active_rows(active)
        if base:
            selected=list(active)
        elif compact:
            selected=real
        elif name=="B3" or name=="B3-noC2":
            selected=c2.choose(real,WIDTH,iteration,use_c2=name=="B3")
        else:
            selected=continuous.choose(real,WIDTH,iteration)
        registry.verify(selected)
        pos=[r.position for r in selected]
        slots=[r.slot for r in selected]
        selected_indices=[row_index[r.identity] for r in selected]
        selected_status=[r.status for r in selected]
        if base and not fresh:
            # Dense positions continue for finished rows exactly as in sample30.
            pos=[cache.index]*len(slots)
        scheduler_cpu_s+=time.perf_counter()-begin

        if fresh and not dense:
            t=time.perf_counter()
            new_indices=[row_index[r.identity] for r in fresh]
            cache.prefill([r.slot for r in fresh],prop[new_indices],sym[new_indices])
            if gpu:torch.cuda.synchronize()
            elapsed=time.perf_counter()-t
            prefill_segments.append(elapsed)
            for r in fresh:r.prefill_s=elapsed
        if not selected:
            for r in [r for r in active if r.status is not Status.ACTIVE]:
                registry.release(r)
                active.remove(r)
            continue

        if dense:
            if fresh:
                dense_input=torch.full((len(selected),1),bos,device=device,dtype=torch.long)
                batch_prop,batch_sym=prop[selected_indices],sym[selected_indices]
            elif compact and len(selected)!=len(active):
                indices=[i for i,r in enumerate(active) if r.status is Status.ACTIVE]
                index=torch.as_tensor(indices,device=device)
                cache_copy_bytes+=compact_cache(cache,index)
                dense_input,batch_prop,batch_sym=(x.index_select(0,index) for x in (dense_input,batch_prop,batch_sym))
            if fresh:
                t=time.perf_counter()
                logits=cache(dense_input,batch_prop,batch_sym)[0][:,-1,:]
                if gpu:torch.cuda.synchronize()
                elapsed=time.perf_counter()-t
                prefill_segments.append(elapsed)
                for r in fresh:r.prefill_s=elapsed  # native prefill + BOS decode
            else:
                logits=cache(dense_input,batch_prop,batch_sym)[0][:,-1,:]
        else:
            tokens=torch.tensor([[r.generated[-1] if r.position else bos] for r in selected],device=device)
            logits=cache.decode(slots,pos,tokens)[:,-1,:]

        phase_model=time.perf_counter()
        allowed=torch.zeros((len(selected),len(g.stoi)),dtype=torch.bool,device="cpu")
        legal=[]
        dead=[]
        for i,(r,position,stat) in enumerate(zip(selected,pos,selected_status,strict=True)):
            if stat is Status.ACTIVE:
                ids=masks.allowed_ids(r.prefix,WINDOW-position)
                is_dead=not ids
            else:
                ids=(eos,)
                is_dead=False
            legal.append(tuple(sorted(ids)))
            allowed[i,list(ids if ids else (eos,))]=True
            dead.append(is_dead)
        after_mask=time.perf_counter()
        scaled=logits/.9
        masked=scaled.masked_fill(~allowed.to(device),-torch.inf)
        filtered=p16.p15.filtered(masked,50,.9)
        prob=torch.softmax(filtered,dim=-1)
        ix=torch.as_tensor(selected_indices,device=device)
        ti=torch.as_tensor(pos,device=device)
        choices=draw(prob,uniforms[ix,ti])
        flags=torch.isfinite(logits).all(-1)&torch.isfinite(prob).all(-1)
        tokens=choices.tolist()
        numeric=flags.tolist()
        if trace:
            raw_cpu=logits.cpu().numpy()
            filt_cpu=torch.isfinite(filtered).cpu().numpy()
            prob_cpu=prob.cpu().numpy()
        now=time.perf_counter()-wall0
        tail_rows=0
        for i,r in enumerate(selected):
            if selected_status[i] is not Status.ACTIVE:
                tail_rows+=1
                continue
            position=r.position
            if trace:
                key=(r.identity,position)
                traces[key]=(raw_cpu[i].copy(),filt_cpu[i].copy(),prob_cpu[i].copy(),legal[i],tokens[i])
            r.last_iteration=iteration
            if not numeric[i]:
                r.finish(Status.NUMERIC,now,"non-finite score or probability")
                continue
            token=tokens[i]
            r.generated.append(token)
            if r.first_token is None:r.first_token=now
            if dead[i]:
                r.finish(Status.C2,now,"frozen empty-support EOS sentinel")
            elif token==eos:
                r.prefix.append(g.itos[token])
                r.finish(Status.EOS,now)
            else:
                r.prefix.append(g.itos[token])
                if r.position==WINDOW:
                    r.finish(Status.LIMIT,now,"fixed 415-token window")
        if dense:
            dense_input=torch.cat((dense_input,choices[:,None]),dim=1)
            dead_original_rows+=tail_rows
            if compact:
                survivors=[i for i,r in enumerate(selected) if r.status is Status.ACTIVE]
                if survivors and len(survivors)!=len(selected):
                    ix=torch.as_tensor(survivors,device=device)
                    cache_copy_bytes+=compact_cache(cache,ix)
                    dense_input,batch_prop,batch_sym=(x.index_select(0,ix) for x in (dense_input,batch_prop,batch_sym))
                for r in list(active):
                    if r.status is not Status.ACTIVE:registry.release(r)
                active=[selected[i] for i in survivors]
            elif cache.index==WINDOW:
                if any(r.status is Status.ACTIVE for r in active):
                    raise ValueError("Unfinished job at static horizon")
                for r in active:registry.release(r)
                active=[]
            cache_bytes=sum(x.numel()*x.element_size() for buffers in cache.storage.values() for x in buffers)
        else:
            for r in list(active):
                if r.status is not Status.ACTIVE:
                    registry.release(r)
                    active.remove(r)
            cache_bytes=cache.allocated_bytes
        max_kv=max(max_kv,cache_bytes)
        if not dense:cache_copy_bytes+=cache.copy_bytes;cache.copy_bytes=0
        iterations.append(dict(iteration=iteration,prefill_rows=len(fresh),physical_rows=len(selected),active_rows=len(selected)-tail_rows,
            post_terminal_rows=tail_rows,padded_attention_slots=sum(max(pos)-p for p in pos),max_context=max(pos)+2,
            python_mask_s=after_mask-phase_model,step_wall_s=time.perf_counter()-begin,kv_allocated_bytes=cache_bytes))
        iteration+=1

    if gpu:
        last_event.record()
        last_event.synchronize()
    total=time.perf_counter()-wall0
    receipts=[]
    for r in all_requests:
        token_ids=r.generated+[eos]*(WINDOW-r.position) if r.status in (Status.EOS,Status.C2) else r.generated
        body,first,readout=decode_completion(token_ids)
        if r.status not in {Status.EOS,Status.C2,Status.LIMIT}:
            body,readout="",r.status.value
        receipts.append(r.spec|dict(token_ids=token_ids,logical_tokens=r.position,first_eos=first,slices=body or "",
             sample_id=r.identity,rng_seed=r.spec["rng"],readout_status=readout,terminal=r.status.value,
             wait_s=r.first_service,ttft_s=r.first_token,prefill_s=r.prefill_s,completion_s=r.ended,
             decode_service_span_s=(r.ended-r.first_token if r.first_token is not None else None),
             e2_identity_proxy=digest(body or ""),reason=r.diagnostic))
    return dict(records=receipts,trace=traces,timing=dict(wall_s=total,
            cuda_stream_interval_s=start_event.elapsed_time(last_event)/1000 if gpu else None,
            kernel_s=None, peak_kv_bytes=max_kv, cache_copy_bytes=cache_copy_bytes,
            peak_allocated=torch.cuda.max_memory_allocated() if gpu else None,
            peak_reserved=torch.cuda.max_memory_reserved() if gpu else None, dead_original_rows=dead_original_rows,
            scheduler_cpu_s=scheduler_cpu_s,prefill_wall_s=sum(prefill_segments),full_function_s=time.perf_counter()-started),
            iterations=iterations)

def compare(base, cand, label, trace=True):
    coll=("token_ids","first_eos","slices","terminal","readout_status")
    a={r["request_id"]:r for r in base["records"]}
    b={r["request_id"]:r for r in cand["records"]}
    assert set(a)==set(b)
    rows=[]
    if trace:
        by_id={k:[] for k in a}
        for k,v in base["trace"].items():by_id[k[0]].append((k,v))
    for k,r in a.items():
        scale=tv=0.0
        mask=support=trace_token=True
        first=None
        if trace:
            for key,left in by_id[k]:
                right=cand["trace"].get(key)
                if right is None:
                    first=key[1] if first is None else first
                    mask=support=trace_token=False
                    break
                dif=float(np.max(np.abs(left[0]-right[0])))
                this_tv=float(np.abs(left[2]-right[2]).sum())/2
                scale=max(scale,dif)
                tv=max(tv,this_tv)
                mask &= left[3]==right[3]
                support &= np.array_equal(left[1],right[1])
                trace_token &= left[4]==right[4]
                if first is None and (not (mask and support and trace_token) or dif>1e-4 or this_tv>2e-5):
                    first=key[1]
                    trace_token &= left[4]==right[4]
        fields={n:r[n]==b[k][n] for n in coll}
        equivalent=all(fields.values()) and mask and support and trace_token and scale<=1e-4 and tv<=2e-5
        rows.append(dict(arm=label,request_id=k,**fields,mask=mask if trace else None,filter_support=support if trace else None,
                    max_logit_abs=scale if trace else None,max_tv=tv if trace else None,first_difference=first,equivalent=equivalent,
                    evidence="per-step" if trace else "sequence endpoint"))
    return rows

def freeze_data():
    old=stage(104)
    lock=read(old/"checkpoints/10401/MLE/done.json")["selected"]
    path=Path(lock["path"])
    assert sha(path)==lock["sha256"]
    vocab=stage(100)/"manifests/vocabulary.json"
    vt=read(vocab)
    assert len(vt)==183 and sorted(vt.values())==list(range(183))
    emit(MANIFEST/"P107_checkpoint_manifest.csv",[dict(checkpoint=str(path),sha256=lock["sha256"],
         selected_step=lock["step"],training_seed=10401,role="main MLE head",vocabulary=str(vocab),vocabulary_sha256=sha(vocab))])
    old_requests=read(old/"manifests/rosters.json")
    existing={q["request_id"] for p in old_requests.values() for q in p["formal"]}
    used={int(q["rng"]) for p in old_requests.values() for q in p["formal"]}
    scores=read(MANIFEST/"history_summary.json")["per_system_median_steps"]
    systems=sorted(scores,key=lambda x:(scores[x],x))
    assert set(systems)==set(p16.p15.SYSTEMS)
    records=[]
    for name,n in (("dev",60),("formal",240)):
        for i in range(n):
            cohort=f"P107-{name}-{i:04d}"
            rand=int(digest(cohort+"/request-rng")[:12],16)%(2**31-1)
            assert rand not in used and cohort not in existing
            used.add(rand)
            existing.add(cohort)
            system=systems[(i*3+i//20)%len(systems)]
            group=systems.index(system)
            records.append(dict(split=name,request_id=cohort,candidate_id=i,rng=rand,target_system=system,
                 condition=dict(formation_energy_per_atom=(-1.5,-1.,-.5)[(i+i//7)%3]),
                 expected_workload="short" if group<2 else "long" if group>=5 else "mid",historical_system_median=scores[system],
                 checkpoint_sha=lock["sha256"],tokenizer_sha=sha(vocab),decode="C2",temperature=.9,top_k=50,top_p=.9,window=415))
    emit(MANIFEST/"P107_request_manifest.csv",records)
    save(MANIFEST/"requests.json",records)
    src=HERE/"src"
    candidate_sources=sorted(src.glob("*.py"))
    linked_sources=[Path(mod.__file__) for mod in [p16,p16.p15]]
    linked_sources.extend([EXP/"P17_cross_attention/src/kv.py",EXP/"P30_constrained_curriculum/src/mask30.py",
                           PROJECT/"p15_20261122/src/constraints.py"])
    emit(MANIFEST/"P107_scheduler_manifest.csv",[dict(path=str(f),sha256=sha(f)) for f in [*candidate_sources,*linked_sources]])
    plan=dict(width=WIDTH,resident=RESIDENT,gpu_max_s=5400,smoke_max_s=360,warmups=1,repetitions=3,
              arm_orders=[],new_rng="PCG64DXSM per RequestID and epoch, stable per request Token index",model=lock,
              primary_arms=ARMS,extra_diagnostics=OTHER,choices=dict(max_age=c2.MAX_AGE,closure_weight=c2.CLOSURE_WEIGHT,
              eos_bonus=c2.EOS_BONUS,prefix_bucket=c2.BUCKET))
    gen=random.Random(107923)
    for _ in range(3):plan["arm_orders"].append(gen.sample([*ARMS,*OTHER],len(ARMS)+len(OTHER)))
    save(MANIFEST/"execution_plan.json",plan)

def load_model():
    from arch46 import Replica
    lock=read(MANIFEST/"execution_plan.json")["model"]
    p=Path(lock["path"])
    assert sha(p)==lock["sha256"]
    record=torch.load(p,weights_only=True,map_location="cpu")
    contract=read(stage(104)/"manifests/training_contract.json")
    assert (record["seed"],record["arm"],record["source_sha256"],record["step"])==(10401,"MLE",contract["source"]["sha"],lock["step"])
    net=Replica("M1",42)
    net.load_state_dict(record["model"],strict=True)
    return net.base.eval().cuda()

def configure():
    if socket.gethostname().split(".")[0]!="compute-2" or not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-"):
        raise RuntimeError("Requires authorized compute-2 GPU UUID")
    if os.environ.get("P107_LEASE")!="authorized":
        raise RuntimeError("Requires P107 resource guard")
    if read(MANIFEST/"cpu_gate.json")["result"]!="PASS":raise RuntimeError("CPU gate did not pass")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1

def persist(folder,res):
    save(folder/"requests.json",res["records"])
    save(folder/"timing.json",res["timing"])
    emit(folder/"iterations.csv",res["iterations"])

@torch.inference_mode()
def run(stage_name):
    configure()
    grammar=p16.p15.Grammar(read(stage(100)/"manifests/vocabulary.json"))
    model=load_model()
    card=torch.device("cuda:0")
    specs=read(MANIFEST/"requests.json")
    dev=[r for r in specs if r["split"]=="dev"]
    stage_root=HERE/"generated"/stage_name
    arm_order=(*ARMS,*OTHER)
    if stage_name=="smoke":
        # No historical request ID is injected. Native B0 uses the production seed and shape rule.
        from generate86 import batch
        a=dev[:20]
        n=[dict(x,rng=a[0]["rng"],batch_id=0,crystal_group="P107-native-smoke") for x in a]
        locked=read(MANIFEST/"execution_plan.json")["model"]
        original=batch(model,grammar,n,"smoke","P107-native",dict(temperature=.9,training_seed=10401,sha256=locked["sha256"]),"C2")
        save(stage_root/"B0-native.json",original)
        results={}
        evid=[]
        for arm in arm_order:
            z=run_phase(arm,dev,model,grammar,card,trace=True)
            persist(stage_root/arm,z)
            print("smoke",arm,z["timing"]["wall_s"],flush=True)
            if arm=="B0":
                results[arm]=z
            else:
                comparisons=compare(results["B0"],z,arm)
                evid.extend(comparisons)
                emit(REPORT/"P107_output_equivalence.csv",evid)
        fail=[r for r in evid if not r["equivalent"]]
        save(MANIFEST/"gpu_smoke_result.json",dict(status="STOP" if fail else "PASS",first_failures=fail[:24],
             failed_comparisons=len(fail),checked=len(evid)))
        if fail:return 2
        return 0
    if read(MANIFEST/"gpu_smoke_result.json")["status"]!="PASS":return 3
    for arm in arm_order:
        print("warmup",arm,flush=True)
        run_phase(arm,dev[:20],model,grammar,card)
    formal=[r for r in specs if r["split"]=="formal"]
    order=read(MANIFEST/"execution_plan.json")["arm_orders"]
    for i,arms in enumerate(order):
        results={}
        for arm in arms:
            z=run_phase(arm,formal,model,grammar,card)
            persist(stage_root/f"rep{i}"/arm,z)
            results[arm]=z
            print("formal",i,arm,z["timing"]["wall_s"],flush=True)
        comp=[dict(replicate=i,**line) for arm in arms if arm!="B0" for line in compare(results["B0"],results[arm],arm,trace=False)]
        emit(stage_root/f"rep{i}"/"output_parity.csv",comp)
        if any(not r["equivalent"] for r in comp):
            save(MANIFEST/"formal_result.json",dict(status="STOP",replicate=i,reason="endpoint disagreement"))
            return 4
    save(MANIFEST/"formal_result.json",dict(status="PASS",repetitions=3))
    return 0

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","smoke","formal"))
    args=parser.parse_args()
    if args.stage=="freeze":freeze_data()
    else:raise SystemExit(run(args.stage))

