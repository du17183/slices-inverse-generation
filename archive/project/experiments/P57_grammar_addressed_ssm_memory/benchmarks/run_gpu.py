"""Run only authorized frozen-prefix and synthetic hidden-state H20 measures."""
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np
import torch

from contracts import (CONF, CASES, delta, touch, baseline, mathematical, arch_equivalence,
                       branch, causal, parameter_counts, conditions, save_json)
from memory import Adapter, Event, NodeMemory
from model_cache import Engine, GrammarTrack, conditioned_prefix, readout
from model_cache import load_model
from recurrence import projection

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "benchmarks"


def device_snapshot():
    return subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["P57_PHYSICAL"], "--query-gpu=index,uuid,name,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=8).strip()


def guard():
    snapshot = device_snapshot()
    fields = [x.strip() for x in snapshot.split(",")]
    free, use = map(int, fields[-2:])
    label = fields[1]
    if label != os.environ["CUDA_VISIBLE_DEVICES"] or "H20" not in fields[2] or fields[0] != os.environ["P57_PHYSICAL"]:
        raise RuntimeError(f"Wrong physical GPU mapping: {snapshot}")
    if free < CONF["min_free_mib"] or use >= CONF["max_shared_utilization_pct"]:
        print("Resource contention; pausing before further tests:", snapshot, flush=True)
        time.sleep(10)
        snapshot = device_snapshot()
        free, use = map(int, [x.strip() for x in snapshot.split(",")][-2:])
        if free < CONF["min_free_mib"] or use >= CONF["max_shared_utilization_pct"]:
            raise RuntimeError(f"Shared resource limit: {snapshot}")
    with (OUT/"contention_checks.jsonl").open("a") as f:
        f.write(json.dumps({"timestamp":time.time(),"record":snapshot})+"\n")
    return snapshot


def stats(values):
    q=np.percentile(values,[50,95,99])
    return dict(p50=float(q[0]), p95=float(q[1]), p99=float(q[2]), minimum=min(values), maximum=max(values))


def timing(call, events):
    first,last=events
    start=time.perf_counter_ns()
    first.record()
    value=call()
    last.record()
    last.synchronize()
    end=time.perf_counter_ns()
    return (end-start)/1e6, first.elapsed_time(last)


def launches(call):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profiler:
        call()
        torch.cuda.synchronize()
    groups={}
    for event in profiler.events():
        if str(event.device_type).endswith(".CUDA") and "Memcpy" not in event.name:
            groups[event.name]=groups.get(event.name,0)+1
    return dict(count=sum(groups.values()), kernel_names=groups)


def measure(group, funcs, lengths=1, profile=False, stream=False):
    group_start=time.perf_counter()
    events=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    metrics={}
    names=list(funcs)
    for name, call in funcs.items():
        start=time.perf_counter();call();torch.cuda.synchronize()
        first=time.perf_counter()-start
        warm=[timing(call,events)[0] for _ in range(CONF["warmup_repeats"])]
        metrics[name]=dict(first_call_s=first, warmup_wall_ms=warm, wall_ms=[],gpu_span_ms=[])
    for r in range(CONF["steady_repeats"]):
        permutation=names[r%len(names):]+names[:r%len(names)]
        for name in permutation:
            wall,gpu=timing(funcs[name],events)
            metrics[name]["wall_ms"].append(wall)
            metrics[name]["gpu_span_ms"].append(gpu)
    for name, call in funcs.items():
        record=metrics[name]
        record["wall_stats_ms"]=stats(record["wall_ms"])
        record["gpu_span_stats_ms"]=stats(record["gpu_span_ms"])
        if stream:
            record["tokens_per_second"]=1000*lengths/record["wall_stats_ms"]["p50"]
        torch.cuda.synchronize()
        start=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        value=call()
        torch.cuda.synchronize()
        after=torch.cuda.memory_allocated()
        peak=torch.cuda.max_memory_allocated()
        record.update(before_bytes=start, peak_bytes=peak, reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                      returned_tensor_delta_bytes=after-start, temporary_peak_over_return_bytes=max(0,peak-max(start,after)))
        del value
        if profile:
            try:
                record["launches"]=launches(call)
            except RuntimeError as exc:
                record["launches"]={"status":"unavailable","error":str(exc)}
    payload=dict(group=group, repeats=CONF["steady_repeats"], torch_cuda_seconds=time.perf_counter()-group_start,result=metrics)
    with (OUT/"steady_timings.jsonl").open("a") as f:
        f.write(json.dumps(payload,allow_nan=False)+"\n")
    print("benchmarked",group,{n:r["wall_stats_ms"]["p50"] for n,r in metrics.items()},flush=True)
    return metrics


def cold_kernel_smoke(adapter):
    t0=time.perf_counter()
    h=torch.linspace(-.5,.5,128,device="cuda").reshape(1,1,128)
    logs=[]
    for name, quantize in (("FP32", False),("BF16",True)):
        values=projection(adapter.core,h,quantize)
        s=adapter.initial(h)
        torch.cuda.synchronize()
        first=time.perf_counter()
        y,z=adapter.backend(*values,s)
        torch.cuda.synchronize()
        first=time.perf_counter()-first
        repeated=time.perf_counter()
        adapter.backend(*values,s)
        torch.cuda.synchronize()
        steady=time.perf_counter()-repeated
        assert torch.isfinite(y).all() and torch.isfinite(z).all()
        logs.append(dict(projection=name, first_call_includes_triton_compile_s=first,
                         second_call_s=steady, explicit_compile_only_time=None))
    assert any((HERE/"runtime/cache/triton").rglob("*.json"))
    save_json(OUT/"kernel_cold_start.json",dict(wall_seconds=time.perf_counter()-t0, modes=logs,
        interpretation="First call includes JIT, launch and synchronize; steady samples exclude it."))
    return logs


def live_bytes(cp):
    kv=sum(x.numel()*x.element_size() for pair in cp.cache for x in pair)
    ssm=cp.ssm.numel()*cp.ssm.element_size() if cp.ssm is not None else 0
    mem=cp.memory.bank.numel()*cp.memory.bank.element_size() if cp.memory is not None else 0
    return dict(kv=kv,ssm=ssm,node_bank=mem,active_nodes=cp.memory.version if cp.memory is not None else 0)


def benchmarks(eng, off, cases):
    out={}
    for name in ("32","64","128","256","longest"):
        guard()
        row=cases[name]
        ids=row["tokens"]
        p,s=conditions(row,"cuda")
        xt=eng.tokens(ids)
        base,_,_=off.prefill("measure",ids[:-1],p,s)
        full,_,_=eng.prefill("measure",ids[:-1],p,s)
        def orig():
            return eng.model(xt,prop=p,sym=s)[0]
        full_call=lambda: eng.prefill("measure",ids,p,s)
        plain=lambda: off.prefill("measure",ids,p,s)
        length=len(ids)
        do_profile=name in ("128","longest")
        prefill=measure("prefill_"+name, {"native":orig,"cached_baseline":plain,"ga_srm":full_call},
                        length,do_profile,True)
        dec=measure("decode_"+name, {"cached_baseline":lambda: off.step(base,ids[-1]),
                                    "ga_srm":lambda: eng.step(full,ids[-1])},1,do_profile,True)
        p50=dec["ga_srm"]["wall_stats_ms"]["p50"]/dec["cached_baseline"]["wall_stats_ms"]["p50"]
        p95=dec["ga_srm"]["wall_stats_ms"]["p95"]/dec["cached_baseline"]["wall_stats_ms"]["p95"]
        # Both modes hold the same backing test data at measurement start. Compare peak over own baseline.
        extra=(dec["ga_srm"]["peak_bytes"]-dec["ga_srm"]["before_bytes"])-(
             dec["cached_baseline"]["peak_bytes"]-dec["cached_baseline"]["before_bytes"])
        out[name]=dict(length=length,p50_ratio=p50,p95_ratio=p95,extra_peak_allocated_bytes=extra,
                       persistent_disabled_cache=live_bytes(base),persistent_ga_cache=live_bytes(full),
                       raw_event=eng.tracker.parse(ids)[1][-1].role)
        save_json(OUT/"e2e_overhead.json",out)
    return out


def component_bench(eng,cases):
    adapter=eng.adapter
    for T in sorted(set([32,64,128,256,512,len(cases["longest"]["tokens"])])):
        guard()
        h=torch.zeros(T,512,device="cuda")
        h[:,0]=torch.linspace(0,1,T,device="cuda")
        events=[Event("BOS",0,0)]
        events.extend(Event("NODE",i,i,i-1,-1,"Si") if i<=8 else
                      Event("U",i,8,-1,0) if i%3==0 else Event("V",i,8) for i in range(1,T))
        state=adapter.initial(h)
        variant=lambda mode: adapter.complete(h,events,eng.tracker.slots,mode)
        rows={"baseline_head_on_captured_state":lambda: readout(eng.model,h),
              "p56_ssm":lambda: adapter.core_sequence(adapter.dn(h)[None],state),
              "ssm_node_memory":lambda: variant("memory"),
              "ssm_grammar_retrieval":lambda: variant("retrieval"),
              "complete":lambda: variant("complete")}
        measure(f"component_prefill_{T}",rows,T,T in (128,512),True)
    for count in sorted(set(CONF["node_counts"]+[eng.tracker.slots])):
        guard()
        hidden=torch.ones(128,device="cuda")
        bank=NodeMemory(hidden,slots=max(count,eng.tracker.slots))
        for i in range(count):
            bank.write(i,hidden,i,"Si")
        cp=bank.snapshot()
        z=torch.zeros(1,512,device="cuda")
        r=bank.read([0] if count else [-1])[0]
        s=torch.ones(1,128,device="cuda")
        # Each write includes creation of its same-sized scratch copy so no stale state is mutated.
        def write():
            local=bank.clone()
            slot=max(count-1,0)
            local.metadata[slot]=None
            local.write(slot,hidden,0,"Si")
            return local
        measure(f"node_storage_{count}",{
            "read":lambda:bank.read([count-1]),"write_with_copy":write,"snapshot":bank.snapshot,
            "restore":lambda:bank.restore(cp),"fusion":lambda:adapter.combine(adapter.dn(z),s,r)},
            profile=count in (0,eng.tracker.slots))
    row=cases["closure"]
    p,s=conditions(row,"cuda")
    seq=row["tokens"]
    pos=next(e.position for e in eng.tracker.parse(seq)[1] if e.role=="U")
    c,_,_=eng.prefill("timed_branch",seq[:pos],p,s)
    saved=eng.snapshot(c)
    deep,_,_=eng.prefill("timed_branch",seq,p,s)
    result=measure("c2_transaction",{"snapshot":lambda:eng.snapshot(c),"restore":lambda:eng.restore(deep,saved),
        "branch_and_rollback":lambda:eng.restore(eng.step(c,seq[pos])[0],saved)},profile=True)
    return result


def main():
    if socket.gethostname()!="compute-2" or os.environ.get("P57_PHYSICAL") not in ("0","5"):
        raise RuntimeError("Unauthorized host/card")
    if json.loads((HERE/"data/cpu_tests.json").read_text())["status"]!="PASS":
        raise RuntimeError("CPU gate is closed")
    if (OUT/"resource_start.json").exists():
        raise RuntimeError("Already attempted; archive evidence before any separately authorized attempt")
    guard()
    start=time.monotonic()
    save_json(OUT/"resource_start.json",dict(host=socket.gethostname(), timestamp=time.time(), wall_monotonic=start,
        gpu=os.environ["P57_PHYSICAL"], visible=os.environ["CUDA_VISIBLE_DEVICES"]))
    try:
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32=False
        if torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(9,0):
            raise RuntimeError("Unexpected GPU topology or H20 capability")
        torch.manual_seed(560042)
        tracker=GrammarTrack()
        eng=Engine(load_model("cuda"),Adapter("cuda").to("cuda").eval(),tracker)
        eng.adapter.alpha.fill_(1.)
        off=Engine(eng.model,None,tracker,False)
        ledger={}
        cases=json.loads(CASES.read_text())
        save_json(OUT/"environment.json",dict(torch=str(torch.__version__),torch_cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
            triton=importlib.metadata.version("triton"), single_visible=True,
            tf32=False, dtype="FP32 backbone and state; FP32/BF16 SSM projections tested",
            physical=os.environ["P57_PHYSICAL"],uuid=os.environ["CUDA_VISIBLE_DEVICES"],resource=guard()))
        cold_kernel_smoke(eng.adapter)
        baseline(eng,cases,ledger,"cuda")
        mathematical(eng,cases,ledger,"cuda")
        guard()
        arch_equivalence(eng,cases,ledger,"cuda")
        branch(eng,cases,ledger,"cuda","cuda")
        causal(eng,cases,ledger,"cuda","cuda")
        save_json(OUT/"correctness.json",dict(status="PASS", tests=ledger,
            parameters=parameter_counts(eng.model,eng.adapter)))
        results=benchmarks(eng,off,cases)
        transactions=component_bench(eng,cases)
        bound=CONF["overhead"]
        fail=[name for name,r in results.items() if r["p50_ratio"]>bound["p50_decode_ratio"]
              or r["p95_ratio"]>bound["p95_decode_ratio"] or r["extra_peak_allocated_bytes"]>bound["extra_allocated_bytes"]]
        roll=transactions["branch_and_rollback"]["wall_stats_ms"]["p95"]
        if roll>bound["rollback_p95_ms"]:
            fail.append("C2 rollback p95")
        save_json(OUT/"performance_gate.json",dict(status="FAIL" if fail else "PASS",failing_cells=fail,rollback_p95_ms=roll))
        guard()
        if fail:
            raise RuntimeError(f"Prespecified performance limit: {fail}")
    finally:
        save_json(OUT/"python_exit.json",dict(timestamp=time.time(),active_wall_s=time.monotonic()-start))


if __name__=="__main__":
    with torch.inference_mode():
        main()
