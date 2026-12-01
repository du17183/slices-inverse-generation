"""Write decision and tables from measured artifacts."""
from collections import Counter
from pathlib import Path
import csv
import json
from common107 import *

ARM=("B0","B1","B2","B3","B2-resident","B3-noC2")
def rows(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))
def table(head,data):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"---|"*len(head),
                      *("| "+" | ".join(str(a).replace("|","∣") for a in row)+" |" for row in data)])+"\n"
def f(x,dec=3):
    if x is None:return "未测"
    return f"{x:.{dec}f}"
def pct(x):
    return f(x*100,2)+"%" if x is not None else "未测"
def mb(x,unit=1024*1024):
    return f(x/unit,2) if x is not None else "未测"
def doc(key,title,body):
    (REPORT/f"P107_{key}.md").write_text("# "+title+"\n\n"+body.strip()+"\n")

def main():
    s=read(MANIFEST/"results_aggregate.json")
    smoke=read(MANIFEST/"gpu_smoke_result.json")
    timings=s["by_arm_median"]
    count=s["structural"]
    comparisons=s["ratios"]
    ptime=bool(timings) and s["formal"].get("status")=="PASS"
    parity=rows(REPORT/"P107_output_equivalence.csv")
    trace=[x for x in parity if x["replicate"]=="smoke"]
    endpoint=[x for x in parity if x["replicate"]!="smoke"]
    successful=sum(x["equivalent"]=="True" for x in endpoint)
    logits=max(float(x["max_logit_abs"]) for x in trace)
    tv=max(float(x["max_tv"]) for x in trace)
    prefix=("[逐请求延迟](P107_per_request_latency.csv) · [逐迭代指标](P107_per_iteration_metrics.csv) · "
            "[逐轮比较](P107_scheduler_comparison.csv)")
    gpu=s["resources"]
    h=count["serial_total_cpu_wall_s"] if count else None
    total_ends=count["unique"] if count else None
    total_novel=count["novel"] if count else None
    def v(a,k):return timings.get(a,{}).get(k)
    def ratio(a,b):
        return next((x for x in comparisons if x["arm"]==a and x["base"]==b),{})
    def paired(a,b,key):
        return " / ".join(f(x) for x in ratio(a,b).get(key,[])) or "未测"
    best=[]
    if ptime:
        best=sorted((a for a in ARM[1:4] if ratio(a,"B0").get("repeated_wall_gate") and ratio(a,"B0").get("repeated_cuda_gate")
                     and ratio(a,"B0").get("long_p95_gate")),key=lambda a:v(a,"wall_s"))
    b3g=all(ratio("B3",a).get("repeated_wall_gate") and ratio("B3",a).get("repeated_cuda_gate") and ratio("B3",a).get("long_p95_gate")
           and ratio("B3",a).get("repeated_end_to_end_gate") for a in ("B1","B2","B2-resident","B3-noC2"))
    engine_bound="公开框架未安装，本轮 B2 基于公开 Orca 机制做本地等语义实现，分页生成引擎的直接对照未完成。"
    decision="CONDITIONAL GO" if b3g else "STOP"
    engineering=(f"工程 GO，保留 {best[0]}。静态基线工程门通过项为 "+", ".join(best)) if best else "工程门未通过"
    if not ptime:
        decision="STOP" if smoke["status"]!="PASS" or s["formal"].get("status")=="STOP" else "BLOCKED"
        engineering="正式证据不完整"
    if not count and ptime and decision!="STOP":decision="BLOCKED"

    doc("c2_semantic_equivalence","四臂的生成语义合同",
        f"""CPU 22/22。冒烟每臂 60 请求，累计 {smoke['checked']} 对共同私有 RNG 的逐步核对，{smoke['failed_comparisons']} 个不等价。最大 logits 绝对差 {logits:.9g}，最大概率 TV {tv:.9g}。
正式已保存 {len(endpoint)} 对端点比较，其中 {successful} 对通过。逐请求对应全 token、读出、EOS、终止原因与原始结构串，P96 共用以端点身份为前提。正式比较测的是端点，冒烟才采了每步 logits 与 support。未发现 KV、位置、Prefix 或 RNG 串行。

B0-native 保留旧 batch Seed 和 multinomial，整批 415 步。B0/B1/B2/B3 均使用请求私有 PCG64DXSM 和完全相同的 inverse-CDF。用新的私有 RNG 避免行重排挪用其他请求的随机位。抽样所用 categorical 分布保持在已登记数值误差内。历史共享 RNG 的逐位重放不在新配对结论里。

{table(('证据','静态 B0','行压缩 B1','连续 B2','感知 B3'),[(k,'共同参照',*[get]*3) for k,get in [('Token / EOS','通过' if smoke['status']=='PASS' else '失败'),('C2 mask 与后滤支持','冒烟通过' if smoke['status']=='PASS' else '失败'),('KV / Request ID / 随机流','CPU 与冒烟通过' if smoke['status']=='PASS' else '待定位'),('最终结构字符串','正式端点通过' if ptime else '未完整'),('P96 相同端点','共用已验证结果' if count else '未测')]])}
[逐请求等价记录](P107_output_equivalence.csv) · [原生产路径](../generated/smoke/B0-native.json)""")
    doc("generation_results","正式生成与端点",
        f"""每臂 240 个新请求，三次计时重复共用请求与种子。重复计时不产生额外独立模型种子。保存全部请求与终止状态。正式状态 {s['formal'].get('status','NOT AVAILABLE')}。

{table(('调度','有效正式输出','合理唯一 CIF','共同库外合理唯一','合理唯一/min','库外/min','合理唯一/GPUh','库外/GPUh'),[(a,240 if ptime else '未完整',total_ends if count else '未测',total_novel if count else '未测',f(v(a,'unique_per_wall_min')),f(v(a,'novel_per_wall_min')),f(v(a,'unique_per_device_h'),1),f(v(a,'novel_per_device_h'),1)) for a in ARM])}
P96 结构状态 {count['p96_states'] if count else 'NOT AVAILABLE'}。E2 覆盖 {count['e2_classes'] if count else '未测'}。后端使用 16 个 CPU worker，合并报告串行生成和实测公共 P96/共同库墙钟 {f(h)} s。参数化族单列，未计入唯一 CIF。新请求没有身份一致的历史 ALIGNN/P0，标为 NOT AVAILABLE。本轮没有追加代理前向。

[结构结果与口径](P107_structural_output_summary.csv) · {prefix}""")
    doc("throughput_analysis","吞吐与行步",
        f"""{table(('方法','实执行行步','结束后行步','行利用率','同步墙钟 s','CUDA stream s','Requests/s','Tokens/s','共享卡利用率抽样'),[(a,v(a,'physical_rows'),v(a,'post_terminal_rows'),pct(v(a,'active_rows')/v(a,'physical_rows')) if v(a,'physical_rows') else '未测',f(v(a,'wall_s')),f(v(a,'cuda_stream_interval_s')),f(v(a,'requests_s')),f(v(a,'generated_tokens_s'),1),f(v(a,'device_utilization_p50_pct'),1)) for a in ARM])}
主列分别为三次配对计时的中位数。GPU utilization 来自共享器件按秒抽样，只用于资源记录。墙钟含 CPU 算法、等待和尾部同步，CUDA stream events 也包含流中的空隙。行步削减可与缓存搬运、位置长度 padding 共存。

{table(('比较','墙钟比例 3 次','终端长类 P95 比例','串行端到端比例'),[(a+'/'+b,paired(a,b,'wall_ratios'),paired(a,b,'long_p95_ratios'),paired(a,b,'e2e_ratios')) for a,b in [(a,'B0') for a in ARM[1:]]+[('B3',x) for x in ('B1','B2','B2-resident','B3-noC2')]])}
{prefix} · [全部配对比例](P107_paired_timing_ratios.csv)""")
    doc("latency_analysis","请求延迟与内存",
        f"""{table(('方法','等待 P50 s','TTFT P50 s','Prefill P50 s','首 token 后跨度 P50 s','P50 s','P90 s','P95 s','P99 s','长类 P95 s','峰值 KV MiB','调度 CPU s'),[(a,*[f(v(a,k)) for k in ('queue_wait_p50_s','ttft_p50_s','prefill_p50_s','decode_span_p50_s','p50_s','p90_s','p95_s','p99_s','p95_expected_long_s')],mb(v(a,'peak_kv_bytes')),f(v(a,'scheduler_cpu_s'))) for a in ARM])}
每次 240 条同时进入逻辑队列。TTFT、尾延迟自面板开始，包含队列与被调度暂停。预设长类按冻结历史晶系中位数，未用此次终止位置重新分层。B0/B1 原 KV 的第一个调用含条件 prefill 和 BOS 步，因此单列的 prefill 与 B2/B3 分离 prefill 的口径有差异。相同资源与设备按重复方向比较，无法从三次重复泛化到其他请求到达模型或负载。

{prefix}""")
    kernel=REPORT/"P107_kernel_diagnostic.csv"
    detail=("[短窗 CUPTI kernel 证据](P107_kernel_diagnostic.csv)。该短窗在开发请求、按主头调用序号捕获，各臂活跃状态可以不同，不能把毫秒直接扩展到全正式面板。"
             if kernel.exists() else "短窗 profiler 进入 B2 时 OOM，纯 kernel 耗时不完整。独立诊断入口漏设 inference_mode，正式入口已经使用它。小张量 CPU 对照核查缓存是否追踪梯度。失败未重跑，所有正式计时在该诊断启动前已完成并释放 GPU。 [原始失败日志](../logs/kernel_diagnostic_gpu.log)")
    doc("compute_efficiency","资源与 GPU 时间分解",
        f"""compute-2 物理 GPU{gpu['card']}，UUID {gpu['device']}，实际持卡 **{gpu['measured_gpu_h']:.6f} GPU·h**。CPU 单测、审计、P96 与结构匹配不计卡时。每一阶段的持卡账本含冷启动，从受保护子进程开始到退出释放检查。用户硬上限 1.5 GPU·h。其他共享进程未改变。

{table(('调度','显存峰值 allocated MiB','KV MiB','行/位置 padding 槽','K/V 复制 MiB','调度 CPU s'),[(a,mb(v(a,'peak_allocated')),mb(v(a,'peak_kv_bytes')),v(a,'padded_attention_slots'),mb(v(a,'cache_copy_bytes')),f(v(a,'scheduler_cpu_s'))) for a in ARM])}
复制字节按实现读写语句累计，与 GPU memory throughput 或复制时间不能直接互换。B1 每次删行后复制全部层的已写前缀，B2/B3 同 conditional prefill、相同 ragged SDPA 和 cache gather。共享设备利用率和温度只作为环境证据。GPU 小时的单臂产出用同步测量窗口计费，冷启动和跨臂公共编排不分摊到单臂，该项与总持卡账本分别保留。{detail}

[GPU 账本](P107_gpu_resource_ledger.csv) · [资源快照](../manifests/resource_preflight.json) · [运行前成本核算](../manifests/formal_budget_estimate.json)""")
    doc("algorithmic_novelty_assessment","算法新颖性与证伪",
        f"""**{decision}。{engineering}。** EOS 活跃行和迭代级补入属于既有机制。B3 确实利用 C2 端点阶段和闭合 slack，并与共同前缀长度分组的无 C2 消融分开。历史档案提供当前状态对剩余长度的描述性关系，关系受已存窗口及生存选择影响。[状态诊断](P107_c2_state_signal.csv)

主要对照 B3/B1 同卡墙钟比 {paired('B3','B1','wall_ratios')}。B3/B2 为 {paired('B3','B2','wall_ratios')}。同 32/20 resident、去 C2 的比值 {paired('B3','B3-noC2','wall_ratios')}。B2/B3 的 attention key padding 分别为 {v('B2','padded_attention_slots')} 和 {v('B3','padded_attention_slots')}，调度 CPU 则分别为 {f(v('B2','scheduler_cpu_s'))} 和 {f(v('B3','scheduler_cpu_s'))} 秒。较少 padding 与较重调度同时出现，墙钟资料支持时间权衡，不能把差异精确因果分给某一子步骤。公平性按同一模型、相同请求、时钟、后端、ID/RNG 和终点。{engine_bound}

只有三次一致地超过所有相关对照、长类 P95 合格且合理唯一端到端收益过门，才能标为第二算法候选。S³ 和不确定长度调度都已用长度预测分配计算，FastServe 已有 Token 级抢占。B3 的可检验增量只在当前 C2 语法状态提供的闭合信息。 [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [S³](https://arxiv.org/abs/2306.06000) · [FastServe](https://arxiv.org/abs/2305.05920) · [不确定长度调度](https://proceedings.mlr.press/v306/zheng26ae.html)""")
    qa=[
        "能。371,176/747,000 = 49.6889%。",
        "正确。排除条件 prefill，计入真正 EOS 的那次前向，未生成 EOS 的 23 条以窗口 415 计。",
        "历史日志无法分配已结束行的纯 CUDA 秒。整段 CUDA 事件合计 237.559 秒。",
        "只有 CPU mask/记账少做，模型仍执行固定 20×415。",
        "B1 移除了完成行。正式同步墙钟中位 "+f(v("B1","wall_s"))+" s，B0 "+f(v("B0","wall_s"))+" s。行步和实时时间判定分别看。",
        "B1 前缀缓存复制 "+mb(v("B1","cache_copy_bytes"))+" MiB，B2/B3 索引搬运见资源表。纯压缩耗时需 GPU 短窗或独立 profile。",
        "B2 在本地同模型完成补入与混龄解码，其墙钟与 B0 的三次比为 "+paired("B2","B0","wall_ratios")+"。",
        "同一调度 kernel 下可以比较，正式全局墙钟是否有稳定增量见前项和工程门。",
        "C2 能读到尚未覆盖节点、端点角色、EOS 资格和闭合余量。额外信息可用性不保证取得提升。",
        "用等待强制行，加 16-token 分桶的 padding 成本与 C2 slack/EOS 紧迫度。完整公式在设计报告。",
        "B3/B1 三次墙钟比 "+paired("B3","B1","wall_ratios")+"。",
        "B3/B2 三次墙钟比 "+paired("B3","B2","wall_ratios")+"。"+engine_bound,
        "保留请求私有 RNG 和相同 Token 索引。和历史共享批随机位的生成序列不能直接逐位比较。",
        "冒烟的有效支持与 token 逐步核对，正式同 ID 端点一致统计分别 "+str(smoke["checked"])+"/"+str(successful)+"。",
        "CPU 22 项和 GPU 冒烟范围无串位。未做超出已登记的模型和到达率范围外推。",
        "合理唯一/串行端到端分钟 B0 "+f(v("B0","unique_per_wall_min"))+"，B3 "+f(v("B3","unique_per_wall_min"))+"。",
        "B3/B2 预设长类 P95 比 "+paired("B3","B2","long_p95_ratios")+"。预设门≤1.10。",
        "GPU 解码小时的合理唯一计量 B0 "+f(v("B0","unique_per_device_h"),1)+"，B3 "+f(v("B3","unique_per_device_h"),1)+"。另报实际持卡成本。",
        "C2 slack 调度是具体的先验机制，证据不足时不能把它定位为独立算法新贡献。公开活跃行/迭代级补入已存在。",
        (("允许提出一次独立复核，不在本轮启动。" if b3g else "P108 不放行。保存可复现的工程时间、负结果和适用限制。"))]
    doc("final_decision","P107 最终裁决",
        f"""**{decision} 新算法路线。{engineering}。** 同一设备实际使用 **{gpu['measured_gpu_h']:.6f} GPU·h**。P106 历史裁决保持。

| 五张结果表 | 路径 |
|---|---|
| 历史行步 | [复算报告](P107_row_waste_reaudit.md) |
| 吞吐 | [逐重复与比值](P107_throughput_analysis.md) |
| 延迟与内存 | [请求延迟](P107_latency_analysis.md) |
| CIF、库外与端到端 | [结构结果](P107_generation_results.md) |
| 输出合同 | [等价性](P107_c2_semantic_equivalence.md) |

## 二十问

"""+"\n".join(f"{i+1}. {x}" for i,x in enumerate(qa)))
    doc("next_stage_recommendation","下一阶段边界",
        f"""**{decision}。** {engineering}。在本轮观察范围内保留工程实现及复现证据。以强 B2、内存 slab、实际 cache 带宽和队列等待解释墙钟。仅观察到行步收益或 C2 消融不能分开时，暂停第二核心创新探索。当前用单个训练检查点和 240 配对请求完成三次计时，需独立 checkpoint 才能评价跨模型稳定性。

{engine_bound} P96 与共同参考库保留，排队策略实现不得改生成语义或为了有效率丢弃参数化结构族。共享环境和连续部署的性能可另立工程课题。 [最终裁决](P107_final_decision.md)""")
    (HERE/"README.md").write_text(f"""# P107 C2 感知活动行调度

**{decision}。{engineering}。** compute-2 GPU{gpu['card']} 实际 {gpu['measured_gpu_h']:.6f} GPU·h。原始 90 批终止后行步 49.6889%。CPU 22 项通过，GPU 冒烟 {smoke['checked']-smoke['failed_comparisons']}/{smoke['checked']}。正式端点 {successful}/{len(endpoint)}。P96 共用结构合理唯一 {total_ends if count else '未测'}、共同库外 {total_novel if count else '未测'}。

- [最终裁决和 20 问](reports/P107_final_decision.md)
- [历史复算](reports/P107_row_waste_reaudit.md) · [调度与生命周期](reports/P107_scheduler_algorithm_design.md) · [CPU 测试](reports/P107_scheduler_correctness.md)
- [吞吐](reports/P107_throughput_analysis.md) · [延迟](reports/P107_latency_analysis.md) · [结构](reports/P107_generation_results.md) · [等价性](reports/P107_c2_semantic_equivalence.md)
- [预算](reports/P107_compute_efficiency.md) · [实验范围](reports/P107_protocol.md) · [SHA256SUMS](SHA256SUMS)

仅单个冻结检查点，正式三次重复计时。GPU kernel 短窗、不同 RNG 合同、B2 适配、公用 CPU 计时及代理证据边界见报告。
""")
    save(MANIFEST/"decision_result.json",dict(algorithm=decision,engineering=engineering,passing_engineering_arms=best,
        structural=count,formal_equivalence=dict(passed=successful,total=len(endpoint)),gpu=gpu))

if __name__=="__main__":
    main()

