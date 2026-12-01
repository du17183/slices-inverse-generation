from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations
import hashlib
import math
import statistics as st
from common106 import *

def positions_or_stop(x, length=415):
    return int(x)+1 if x!="" else length

def side_evidence():
    p=stage(104)
    req=rows(p/"reports/P104_generation_all_requests.csv")
    by=defaultdict(list)
    for r in req:by[r["case"]].append(r)
    summary=[]
    for case,t in by.items():
        s=[r for r in t if r["status"]=="UNIQUE_CIF"]
        a=[float(r["ALIGNN"]) for r in s]
        b=[float(r["P0"]) for r in s]
        assert all(map(math.isfinite, a+b))
        hit=Counter(str((r["ALIGNN_hit"]=="True",r["P0_hit"]=="True")) for r in s)
        summary.append(dict(case=case,n=len(t),e3_eligible=len(s),proxy_hit_pairs=hit,pearson=st.correlation(a,b),
             median_absolute_proxy_gap=st.median(abs(x-y) for x,y in zip(a,b,strict=True)),
             exact_repeat_usable=len(s)-len({r["input_sha256"] for r in s}),
             exact_repeat_nonempty=sum(bool(r["raw"]) for r in t)-len({r["input_sha256"] for r in t if r["raw"]}),
             reconstruction_worker_sum_s=sum(float(r["physical_wall_s"]) for r in t),
             reconstruction_p50_s=st.median(float(r["physical_wall_s"]) for r in t),
             first_eos_median=st.median(positions_or_stop(r["first_eos"]) for r in t)))
    emit(D/"p104_proxy_and_endpoint_diagnostics.csv",summary)
    return summary

def toy_contract():
    # These are two categorical rows, not a real model. CDF intervals stay attached
    # to the request, prefix and logical step. Changing how a shared generator hands
    # out draws, on the other hand, can change a request and its later prefix.
    names=("r0","r1","r2","r3")
    budget=9
    def duration(name):
        return {"r0":1,"r1":4,"r2":7,"r3":9}[name]
    def key_uniform(name,pos):
        h=hashlib.sha256(f"P106/synthetic/token/{name}/{pos}".encode()).digest()[:8]
        return Fraction(int.from_bytes(h,"big"),1<<64)
    def schedule(order,compact,shared=False):
        result={r:[] for r in names}
        draw=0
        for step in range(budget):
            active=[r for r in order if step<duration(r)]
            roster=active if compact else order
            for r in roster:
                draw+=1
                w=key_uniform("shared",draw) if shared else key_uniform(r,step)
                if r not in active:continue
                threshold=Fraction(1+sum(result[r]),2+len(result[r]))
                result[r].append(int(w<threshold))
        return result
    base=schedule(names,False)
    assert all(base==schedule(r,True) for r in permutations(names))
    assert schedule(names,False,True)!=schedule(names,True,True)
    # Step-local legal renormalization under top-k/top-p is a different target
    # from sampling the original model conditional on eventually being legal.
    prior=[Fraction(1,2)]*2
    completion=[Fraction(1,10),Fraction(9,10)]
    joint=[x*y for x,y in zip(prior,completion,strict=True)]
    exact=[x/sum(joint) for x in joint]
    assert prior!=exact and exact==[Fraction(1,10),Fraction(9,10)]
    dump(D/"cpu_math_checks.json",dict(synthetic_schedules=24,invariant_with_request_keyed_draw=True,
         shared_generator_counterexample=True,local_mask_prob=[str(x) for x in prior],legal_completion_prob=[str(x) for x in exact],
         limitations="纯 CPU 算术；未比较真实 torch.multinomial 调用、CUDA kernel、KV logits 或 P96 输出"))

def estimate():
    batches=rows(D/"p104_saved_batch_workload.csv")
    assert len(batches)==90
    totals={k:sum(float(z[k]) for z in batches) for k in ("executed_steps","executed_row_steps","theoretical_active_row_steps",
         "theoretical_stop_at_last_eos_dense","wall","held_segment_s","native_mask_cpu_s","native_state_cpu_s")}
    assert totals["executed_row_steps"]==747000
    totals["full_horizon_padding_fraction"]=1-totals["theoretical_active_row_steps"]/totals["executed_row_steps"]
    totals["stop_when_no_active_fraction"]=1-totals["theoretical_stop_at_last_eos_dense"]/totals["executed_row_steps"]
    totals["compact_after_early_stop_fraction"]=1-totals["theoretical_active_row_steps"]/totals["theoretical_stop_at_last_eos_dense"]
    prior=stage(104)/"manifests"
    cpu={k:read(prior/f"P104_{k}_done.json")["wall_s"] for k in ("P96","ALIGNN","P0","matching")}
    totals["historical_pipeline_wall_s_overlapped"]=cpu
    dump(D/"historical_resource_scaling.json",totals)
    r=[]
    for name,arms,seeds,counts,updates,perarm in (
        ("P107 工程无训练 throughput pilot",2,1,96,0,0),("P107 三 Seed 同权重成对核验",2,3,300,0,0),
        ("P107 三 Seed 训练目标 pilot",3,1,96,625,2_876_001),("P107 三 Seed 训练目标正式下限",3,3,300,625,2_876_001),
        ("P107 三 Seed 训练目标精度复核上限",3,3,1000,625,2_876_001)):
        # Reuse frozen archived one-arm observed range; 1.5x margin and 60 s cold start are explicit assumptions.
        if "pilot" in name and seeds==1:name=name.replace("三 Seed 训练目标 pilot","训练目标单 Seed pilot")
        requests=arms*seeds*counts
        gen_low=34*requests/300
        gen_high=54*requests/300*1.5+60
        train_low=(60.48 if updates else 0)*arms*seeds
        train_high=(106.74*1.5 if updates else 0)*arms*seeds
        r.append(dict(scenario=name,arms=arms,seeds=seeds,requests_per_arm_seed=counts,requests=requests,
            training_tokens=perarm*arms*seeds,updates=updates*arms*seeds,train_gpu_hours_low=train_low/3600,train_gpu_hours_high=train_high/3600,
            gen_gpu_hours_low=gen_low/3600,gen_gpu_hours_high=gen_high/3600,gpu_hours_total_low=(gen_low+train_low)/3600,
            gpu_hours_total_high=(gen_high+train_high)/3600,cpu_workflow_minutes_planning_low=10.5*requests/1800,
            cpu_workflow_minutes_planning_high=31.5*requests/1800,
            anchor="P104 34–54s/300 held generation, 60–107s/625 training, compute-2, CPU stages overlapped, no extrapolated guarantee",
            parameters="同 MLE/K2 需要分别登记总参数及可训练数；新头未知",
            memory="历史 allocated 0.74 GiB 生成 / 5.32–5.33 GiB 训练，仅同构计划参照",
            storage="逐请求 raw+receipt+CIF、权重按真实 SHA；不可先承诺 I/O 或文件大小",
            caveat="非授权；无新增结构评价；网络/多机不同；C0 不混入 C2 分母；多项指标与共享卡时间应有实测账本"))
    emit(R/"P106_compute_estimates.csv",r)

if __name__=="__main__":
    side_evidence()
    toy_contract()
    estimate()

