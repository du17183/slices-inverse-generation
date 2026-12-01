"""Produce the audited measurement tables without touching any model."""
import csv
import statistics as st
from collections import Counter,defaultdict
from datetime import datetime
from common107 import *

ARMS=("B0","B1","B2","B3","B2-resident","B3-noC2")
def rows(p):
    with p.open(newline="") as file:return list(csv.DictReader(file))

def q(values,probability):
    x=sorted(v for v in values if v is not None)
    if not x:return None
    index=(len(x)-1)*probability
    lo=int(index)
    return x[lo]+(x[min(lo+1,len(x)-1)]-x[lo])*(index-lo)

def wall(value):
    return round(value,3) if value is not None else "NOT AVAILABLE"

def collect():
    timing,latency,loops=[],[],[]
    for stage_name,rep in [("smoke","smoke"),*((f"formal/rep{i}",f"formal{i}") for i in range(3))]:
        for arm in ARMS:
            d=HERE/"generated"/stage_name/arm
            if not (d/"timing.json").exists():continue
            z=read(d/"timing.json")
            records=read(d/"requests.json")
            tape=rows(d/"iterations.csv")
            iters=[{k:int(x[k]) for k in ("physical_rows","active_rows","post_terminal_rows","prefill_rows","padded_attention_slots")}
                   for x in tape]
            sums={k:sum(x[k] for x in iters) for k in iters[0]}
            end=(d/"timing.json").stat().st_mtime
            timing.append(dict(stage=rep,arm=arm,n=len(records),**z,**sums,estimated_file_completed_epoch=end,
                   row_utilization=sums["active_rows"]/sums["physical_rows"],requests_s=len(records)/z["wall_s"],
                   generated_tokens_s=sum(x["logical_tokens"] for x in records)/z["wall_s"],
                   active_tokens_s=sums["active_rows"]/z["wall_s"],
                   ttft_p50_s=q([r["ttft_s"] for r in records],.5),p50_s=q([r["completion_s"] for r in records],.5),
                   p90_s=q([r["completion_s"] for r in records],.90),p95_s=q([r["completion_s"] for r in records],.95),
                   p99_s=q([r["completion_s"] for r in records],.99),
                   p95_expected_long_s=q([r["completion_s"] for r in records if r["expected_workload"]=="long"],.95),
                   prefill_p50_s=q([r["prefill_s"] for r in records],.5),
                   queue_wait_p50_s=q([r["wait_s"] for r in records],.5),
                   decode_span_p50_s=q([r["decode_service_span_s"] for r in records],.5),
                   terminal_counts=Counter(r["terminal"] for r in records)))
            for r in records:
                latency.append(dict(replicate=rep,arm=arm,**{k:r[k] for k in ("request_id","expected_workload","logical_tokens",
                      "terminal","wait_s","ttft_s","completion_s","prefill_s","decode_service_span_s")}))
            loops.extend(dict(replicate=rep,arm=arm,**r) for r in tape)
    return timing,latency,loops

def run():
    table,latency,loops=collect()
    if not table:
        emit(REPORT/"P107_scheduler_comparison.csv",[dict(status="NOT AVAILABLE: paired engine never completed the smoke")])
        return
    snaps=defaultdict(list)
    ledger=read(MANIFEST/"gpu_ledger.json")
    for ticket in ledger:
        f=LOG/f'{ticket["stage"]}_gpu_snapshots.jsonl'
        if not f.exists():
            continue
        start=datetime.fromisoformat(ticket["utc_start"]).timestamp()
        for line in f.read_text().splitlines():
            row=json.loads(line)
            if "card" in row:
                timestamp=start+row["elapsed_s"]
                snaps[ticket["stage"]].append((timestamp,row["card"]["utilization"],row["apps"]))
    for val in table:
        phase="smoke" if val["stage"]=="smoke" else "formal"
        end=val["estimated_file_completed_epoch"]
        # File persistence occurs after device synchronization. This attribution is approximate.
        chosen=[(u,a) for stamp,u,a in snaps[phase] if end-val["wall_s"]<=stamp<=end]
        val.update(telemetry_n=len(chosen),device_utilization_p50_pct=q([u for u,a in chosen],.5),
                   utilization_scope="shared device samples within estimated arm wall interval")
    emit(REPORT/"P107_scheduler_comparison.csv",table)
    emit(REPORT/"P107_per_request_latency.csv",latency)
    emit(REPORT/"P107_per_iteration_metrics.csv",loops)
    structural=read(MANIFEST/"structural_result.json") if (MANIFEST/"structural_result.json").exists() else None
    state=read(MANIFEST/"formal_result.json") if (MANIFEST/"formal_result.json").exists() else {}
    if (REPORT/"P107_output_equivalence.csv").exists():
        raw=rows(REPORT/"P107_output_equivalence.csv")
        parity=[dict(replicate="smoke",**r) for r in raw if "replicate" not in r or r["replicate"]=="smoke"]
        if raw and "replicate" in raw[0]:
            parity=[r for r in raw if r["replicate"]=="smoke"]
        for p in sorted((HERE/"generated/formal").glob("rep*/output_parity.csv")):
            parity.extend(rows(p))
        emit(REPORT/"P107_output_equivalence.csv",parity)
    if structural and state.get("status")=="PASS":
        for r in table:
            if r["stage"]=="smoke":continue
            cpu=structural["serial_total_cpu_wall_s"]
            denom=cpu+r["wall_s"]
            r.update(serial_e2e_s=denom,unique_per_wall_min=60*structural["unique"]/denom,
                     novel_per_wall_min=60*structural["novel"]/denom,
                     unique_per_device_h=3600*structural["unique"]/r["wall_s"],
                     novel_per_device_h=3600*structural["novel"]/r["wall_s"])
        emit(REPORT/"P107_structural_output_summary.csv",[
             dict(replicate=r["stage"],arm=r["arm"],requests=structural["requests"],unique=structural["unique"],
             novel=structural["novel"],e2=structural["e2_classes"],p96_states=structural["p96_states"],
             common_cpu_s=structural["serial_total_cpu_wall_s"],**{k:r[k] for k in ("serial_e2e_s","unique_per_wall_min",
                 "novel_per_wall_min","unique_per_device_h","novel_per_device_h")},ALIGNN=structural["ALIGNN"],P0=structural["P0"],
                 common_eval=True,time_contract="observed serial components, CPU reused; no claim of pipeline overlap")
             for r in table if r["stage"]!="smoke"])
    else:
        emit(REPORT/"P107_structural_output_summary.csv",[dict(arm=x,requests=240,
             status="NOT AVAILABLE: no complete equivalent formal/P96 panel",unique=None,novel=None) for x in ARMS])
    emit(REPORT/"P107_scheduler_comparison.csv",table)
    by=defaultdict(list)
    for r in table:
        if r["stage"].startswith("formal"):by[r["arm"]].append(r)
    stats={}
    pairs=[]
    if len(by)==6 and all(len(a)==3 for a in by.values()):
        main_keys=("wall_s","cuda_stream_interval_s","physical_rows","active_rows","post_terminal_rows","padded_attention_slots",
                   "requests_s","generated_tokens_s","active_tokens_s","scheduler_cpu_s","cache_copy_bytes","peak_kv_bytes","peak_allocated",
                   "queue_wait_p50_s","ttft_p50_s","prefill_p50_s","decode_span_p50_s","p50_s","p90_s","p95_s","p99_s",
                   "p95_expected_long_s","serial_e2e_s","unique_per_wall_min","novel_per_wall_min","unique_per_device_h","novel_per_device_h",
                   "device_utilization_p50_pct")
        stats={k:{m:q([x.get(m) for x in value],.5) for m in main_keys} for k,value in by.items()}
        for arm,base in [(x,"B0") for x in ARMS[1:]]+[("B3",x) for x in ("B1","B2","B2-resident","B3-noC2")]:
            a,b=by[arm],by[base]
            assert [r["stage"] for r in a]==[r["stage"] for r in b]
            def ratio(k):
                return [x[k]/y[k] for x,y in zip(a,b,strict=True)] if all(k in v and v[k] for v in [*a,*b]) else []
            wall_ratios=ratio("wall_s")
            wall_median=st.median(wall_ratios)
            cuda_ratios=ratio("cuda_stream_interval_s")
            long=ratio("p95_expected_long_s")
            e2e=ratio("serial_e2e_s")
            pairs.append(dict(arm=arm,base=base,wall_ratios=wall_ratios,wall_median=wall_median,
                 cuda_ratios=cuda_ratios,long_p95_ratios=long,e2e_ratios=e2e,
                 repeated_wall_gate=all(x<1 for x in wall_ratios) and wall_median<=.95,
                 repeated_cuda_gate=len(cuda_ratios)==3 and all(x<1 for x in cuda_ratios) and st.median(cuda_ratios)<=.95,
                 long_p95_gate=all(x<=1.10 for x in long) if long else False,
                 repeated_end_to_end_gate=all(x<1 for x in e2e) and st.median(e2e)<=.95 if e2e else False))
        emit(REPORT/"P107_paired_timing_ratios.csv",pairs)
    save(MANIFEST/"results_aggregate.json",dict(formal=state,by_arm_median=stats,ratios=pairs,structural=structural,
        resources=dict(measured_gpu_h=sum(x["gpu_h"] for x in ledger),device=ledger[0]["uuid"],card=ledger[0]["physical_gpu"]),
        interpretation="No pooled model seeds. Three same-card repeated timings only."))

if __name__=="__main__":
    run()

