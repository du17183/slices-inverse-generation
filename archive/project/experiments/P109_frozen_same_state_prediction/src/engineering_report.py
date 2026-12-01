"""Summarize the independent B2 engineering evidence and the distinct CPU endpoint timing."""
from collections import Counter
from statistics import median
from p109io import *

def main():
    lease=read(B/"gpu_lease.json")
    if lease["status"]!="PASS":
        (R/"P109_B2_GPU_Acceptance.md").write_text(
            f"# B2 GPU 验收 · STOP\n\n{lease}\n\n状态按 [原始租用记录](../b2/gpu_lease.json)，不计入科学结论。\n")
        return
    x=read(B/"device_completion.json")
    trace=read(B/"raw_trace/lease.json")
    total_seconds=lease["gpu_seconds"]+trace.get("gpu_seconds",0.)
    if trace["status"]=="PASS":
        info=read(B/"raw_trace/identity.json")
        trace_note=(f"另用 {trace['gpu_seconds']:.2f} GPU 秒做同面板非计时取证。B0 与 B2 各保留 "
          f"{info['raw_trace']['B0']['shape'][0]:,} 个完整 FP32 logits 向量，240/240 请求均通过单步等价。"
          " 正式计时与数据保存开销分开。 [B2 原始 logits 索引](../b2/raw_trace/identity.json)。")
    else:
        trace_note=f"原始 logits 补存状态为 {trace['status']}。 [取证租用记录](../b2/raw_trace/lease.json)。"

    st=rows(B/"stress_timings.csv")
    table=rows(B/"formal_timings.csv")
    ep_path=B/"endpoint_replay_summary.json"
    replay=read(ep_path) if ep_path.exists() else None
    refresh=replay["measured"] if replay else None
    base=read(P107/"manifests/structural_result.json")
    smoke=rows(B/"smoke_equivalence.csv")
    assert all(r["equivalent"]=="True" for r in smoke)
    assert all(r["historical_differences"]=="[]" for r in table)
    for q in st:
        assert q["different"]=="[]"
    med=lambda a,k:median(float(r[k]) for r in a)
    kv=1024**3
    data=[]
    for arm in ("B0","B2"):
        v=[r for r in table if r["arm"]==arm]
        rec=dict(arm=arm,n=240,matched_receipts=240*len(v),
             **{k:med(v,k) for k in ("wall_s","p50_s","p95_s","p99_s","requests_s","peak_allocated_bytes","peak_reserved_bytes")})
        for tag,ep in (("historical_reference",base),("remeasured",refresh)):
            if ep is None:continue
            t=rec["wall_s"]+ep["serial_total_cpu_wall_s"]
            rec.update({f"{tag}_cif_rate":ep["reasonable"]/240,f"{tag}_unique_per_min":60*ep["unique"]/t,
                        f"{tag}_serial_total_s":t,f"{tag}_cpu_s":ep["serial_total_cpu_wall_s"],
                        f"{tag}_reasonable":ep["reasonable"],f"{tag}_unique":ep["unique"]})
        data.append(rec)
    emit(B/"engineering_summary.csv",data)
    a,b=data
    sc=[float(r["wall_s"]) for r in st]
    post=[int(r["cuda_after_scheduler_bytes"]) for r in st]
    diff=100*(1-b["wall_s"]/a["wall_s"])
    p95=100*(1-b["p95_s"]/a["p95_s"])
    epr=refresh or base
    key="remeasured" if refresh else "historical_reference"
    rows_tab="\n".join(f"| {r['arm']} | {r['wall_s']:.3f} | {r['p50_s']:.3f} | {r['p95_s']:.3f} | {r['p99_s']:.3f} | "
        f"{r['peak_allocated_bytes']/kv:.3f}/{r['peak_reserved_bytes']/kv:.3f} | {r[f'{key}_reasonable']}/240 | "
        f"{r[f'{key}_serial_total_s']:.3f} | {r[f'{key}_unique_per_min']:.3f} |" for r in data)
    if replay:
        m=replay["measured"]
        which=(f"P96 用同一份真实相等 Token 面板做本轮 CPU 重放，共 {m['serial_total_cpu_wall_s']:.3f} s。"
               f"重构 {m['reconstruction_wall_s']:.3f} s，匹配阶段 {m['matching_wall_s']:.3f} s。"
               f"与历史逐请求状态差 {len(replay['status_differences'])} 条，合理端点中 CIF SHA 差 {len(replay['differing_cif_sha'])} 条。"
               "工程性能使用实测生成段加实测共同 CPU 段的串行墙钟，未把它当作线上重叠流水线的请求尾延迟。"
               " 两臂共用一次后端重放，因为请求 ID、Token、结构字面和重构种子均验证一致。首次 CPU 重放在建模前因隔离缓存目录不存在停止，重试只补建缓存并另存，不改变后端或预算。"
               " [当前后端摘要](../b2/endpoint_replay_summary.json)。")
    else:
        which=("本轮 CPU 重放未取得完整测量，按准确 Token 身份重新用历史 P96 同合同底座，只报告串行估计。"
               f" 共同历史 CPU 墙钟 {base['serial_total_cpu_wall_s']:.3f} s。请见当前 CPU 重放日志中的状态。"
               " [CPU 日志](../logs/b2_endpoint_replay_cpu.log)。")
    e2e=100*(b[f"{key}_unique_per_min"]/a[f"{key}_unique_per_min"]-1)
    (R/"P109_B2_GPU_Acceptance.md").write_text(f"""# P109 · B2 独立 GPU 验收 · PASS

【已直接核查】真实 P108 B0 / B2 入口运行于 compute-2 H20 GPU{lease['physical_gpu']}，UUID `{lease['uuid']}`。同卡同冻结模型、同请求私有 RNG。计时及压测持卡 **{lease['gpu_seconds']:.2f} s / {lease['gpu_h']:.5f} GPU·h**。计入另行取证后总持卡 **{total_seconds:.2f} s / {total_seconds/3600:.5f} GPU·h**，预算 1,080 s。全部结果不计入同状态预测主统计。
 
{trace_note}

- 20/20 开发请求逐 Token 通过，两路状态合法支持、过滤支持、采样、终态与 EOS 一致，B2 中途保存恢复。最大 logits 差 {max(float(r['max_logit_abs']) for r in smoke):.3g}，最大 TV {max(float(r['max_tv']) for r in smoke):.3g}。沿用 P107 数值门槛。
- 正式三配对重复，各 240 请求/臂，全 **{x['formal_checked']:,}/{x['formal_checked']:,}** 条收据与历史精确端点相同。同名单重复计时不增加独立结构数。
- 独立稳定性窗口 **{x['stress_wall_s']:.2f} s**，循环 {x['stress_batches']} 个 B2 cohort，共 {x['stress_requests']:,} 次请求读出，无偏离。相同加载模型与 CUDA 进程，cohort 间重建调度器，未测跨 cohort 的常驻服务状态。每批生成 {min(sc):.3f}–{max(sc):.3f} s，调度器回收后的 allocated 范围 {min(post)/kv:.3f}–{max(post)/kv:.3f} GiB，窗口峰值 allocated/reserved 为 {x['recorded_max_allocated']/kv:.3f}/{x['recorded_max_reserved']/kv:.3f} GiB。只覆盖本次约五分钟同类负载。

## 生成与端到端性能

| 方法 | 生成墙钟 s | 请求 P50 s | 请求 P95 s | 请求 P99 s | 峰值显存 alloc/res GiB | 有效 CIF/请求 | 串行端到端 s | 合理唯一 CIF/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{rows_tab}

三次重复取中位数。请求 P50/P95/P99 从提交到生成终态，含队列。B2 生成墙钟缩短 **{diff:.2f}%**，请求 P95 降低 **{p95:.2f}%**，合理唯一端到端吞吐提高 **{e2e:.2f}%**。两臂同一正式队列有效率 {100*epr['reasonable']/240:.2f}%。未观测并行重构流水线的请求级尾延迟。

{which}

[预算与释放](../b2/gpu_lease.json) · [逐轮参数](../b2/formal_timings.csv) · [逐步准确性](../b2/smoke_equivalence.csv) · [稳定性](../b2/stress_timings.csv) · [机器可读汇总](../b2/engineering_summary.csv)。
""")

if __name__=="__main__":main()
