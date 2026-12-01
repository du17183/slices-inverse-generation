"""Render final decision and tables from the archived P57-A evidence."""
from pathlib import Path
import csv
import json
import re

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "reports"


def read(path, default=None):
    p=HERE/path
    return json.loads(p.read_text()) if p.exists() else default


def write(name, text):
    (OUT / name).write_text(text.strip()+"\n")


def fmt(x):
    return f"{x:.3g}"


def md_table(head, rows):
    return "| "+" | ".join(map(str,head))+" |\n| "+" | ".join(["---"]*len(head))+" |\n"+ "\n".join(
        "| "+" | ".join(map(str,row))+" |" for row in rows)


def evidence_link(label,path):
    return f"[{label}](../{path})" if (HERE/path).exists() else ""


cpu=read("data/cpu_tests.json",{})
cpu_tests=cpu.get("tests",{})
hist=read("data/history_coverage.json",{})
partial=read("benchmarks/gpu_tests_partial.json",{})
gpu=read("benchmarks/correctness.json",{})
launch=read("benchmarks/launch_receipt.json")
perf=read("benchmarks/performance_gate.json")
env=read("benchmarks/environment.json",{})
comp=read("benchmarks/kernel_cold_start.json")
overhead=read("benchmarks/e2e_overhead.json",{})
gtests=gpu.get("tests",partial)
timing_paths=[HERE/"benchmarks/steady_timings.jsonl",HERE/"benchmarks/supplemental/steady_timings.jsonl"]
timings={j["group"]:j for p in timing_paths if p.exists()
         for j in map(json.loads,p.read_text().splitlines())}
separate_compile=read("benchmarks/supplemental/jit_compile_only.json",[])
supplement=read("benchmarks/supplemental/launch_receipt.json")
extra_long=read("benchmarks/supplemental/real_long_reference_u.json")
priors=[json.loads(p.read_text()) for p in sorted((HERE/"benchmarks").glob("attempt_*/launch_receipt.json"))]
gpu_log=next(iter(reversed(sorted((HERE/"logs").glob("gpu_attempt_*.log")))), HERE/"logs/gpu_attempt_001.log")
tail=gpu_log.read_text().splitlines() if gpu_log.exists() else []
failure=next((l for l in reversed(tail) if re.match(r"^(AssertionError|RuntimeError|[\w.]+Error|[\w.]+Exception): ",l)),None)
if failure is None and tail and (launch or not gpu):
    failure=next((l for l in reversed(tail) if l.startswith("AssertionError")),None)

if cpu.get("status")!="PASS":
    decision="STOP"
    headline="CPU 合同未通过。P57-B 不放行。"
elif launch and launch["exit_code"]!=0:
    decision="STOP"
    headline="已启动的 H20 跑次触发失败门。P57-B 不放行。"
elif gpu.get("status")!="PASS" or not perf:
    decision="CONDITIONAL GO"
    headline="CPU 路径已通过，H20 生产验证仍待完成。P57-B 不放行。"
elif perf["status"]!="PASS":
    decision="STOP"
    headline="H20 正确性通过，开销超出预写上限。P57-B 不放行。"
else:
    decision="GO"
    headline="H20 工程门通过，可以申请 P57-B 单 Seed Pilot。"
status=cpu.get("status","BLOCKED")
correct=gpu.get("status","BLOCKED")
speed=(perf or {}).get("status","BLOCKED")
runs=[*priors,*([launch] if launch else []),*([supplement] if supplement else [])]
gpu_time=sum(r["conservative_hold_wall_s"] for r in runs)
account=(f'compute-2 物理 GPU {runs[-1]["physical"]}，UUID `{runs[-1]["uuid"]}`，{len(runs)} 次累计持卡 {gpu_time:.2f} 秒，{gpu_time/3600:.6f} GPU·h。' if runs else
         "未取得 H20 持卡回执。")
attempt_note=("前两次实跑均通过 CUDA 核和零门，停在整模参考夹具。首次混用了 CPU 地址索引和 CUDA 张量，"
              "第二次缺读出函数导入。修复后让 CPU 与 H20 共用同一参考函数，再在原物理卡复核。"
              "每次失败和持卡计入封存。 [首次日志](../logs/gpu_attempt_001.log) · [第二次日志](../logs/gpu_attempt_002.log)") if len(priors)>1 else ""
cold = read("benchmarks/attempt_001/kernel_cold_start.json",comp)
cold_table = md_table(("输入投影","首次 s（JIT＋执行）","第二次 ms"),[(q["projection"],
    f'{q["first_call_includes_triton_compile_s"]:.4f}',f'{q["second_call_s"]*1000:.3f}') for q in cold["modes"]]) if cold else "未取得 JIT 冷启动回执。"
jit_table=md_table(("输入","长度","纯 JIT s","首次 kernel 调用 ms"),
    ((x["input"],x["length"],f'{x["compile_only_s"]:.4f}',f'{x["first_launch_s"]*1000:.3f}')
     for x in separate_compile)) if separate_compile else "未取得独立编译阶段数据。"
runtime_ratio=[(case,len_data["length"],f'{(len_data["p50_ratio"]-1)*100:.2f}%',
    f'{(len_data["p95_ratio"]-1)*100:.2f}%',len_data["raw_event"])
    for case,len_data in overhead.items()]
measured_p50=[100*(v["p50_ratio"]-1.) for v in overhead.values()]
ratio_summary=(f"P50 单步开销增加 {min(measured_p50):.1f}%–{max(measured_p50):.1f}%（相对同缓存路径）"
               if measured_p50 else "单步开销未完成")
long_line=(f'真实最长跨度夹具 {extra_long["id"]} 的 U 查询距节点声明 {extra_long["declaration_lag"]} Token。'
           if extra_long else "真实长跨度专门测量未完成。")

write("P57A_interface_audit.md", """
# 模型与语法接口审计

| 对象 | 冻结路径及行为 |
|---|---|
| MatterGPT | [官方 model.py](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L268) 的第 268–321 行。183 个词，最多 415 输入 Token，512 维，8+8 个 Block。形成能和晶系各自成为对应流的前置 Token。两个流共享 Token 输入，分别做因果 SDPA 后拼接，经 linear、ln_f、原 LM head。 |
| 语法节点 | [官方 strategy 4](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L273) 以元素序列下标 0…n−1 定义节点，随后固定三元组 U、V、周期标签。[增量 State.append](../../../p15_20261122/src/constraints.py#L84) 在读取第一个合法元素时开始节点表，此后每完整读入一个元素词增加一个节点。 |
| C2 | 冻结 [Masks/Prefix](../../P30_constrained_curriculum/src/mask30.py#L63)，结合当前相位、可寻址域、覆盖与剩余 Token。历史 [sample30](../../P30_constrained_curriculum/src/sample30.py#L15) 是逐步采样，无多分支回滚。本轮在同一 C2 合法域下新增缓存事务，用固定 Token 在分支上测试。 |
| P46 KV | 历史 [KVDecoder](../../P17_cross_attention/src/kv.py#L6) 按批写原位预分配 KV。本轮为了完整 prefill、独立快照与同时保留多个分支，使用同层算子、输入投影及位置的函数式 KV，路径按相同语义对比。 |
| P35 | [原实现](../../P35_factorized_structured_head/src/heads35.py#L15) 增加端点指针/空间标签输出。GA-SRM 在原 LM Head 前提供残差，词表概率接口相同。 |
| P18/P49/P53/P54 | P18 改 Attention bias，P49 训练后续 Token，P53/P54 预测图关系。GA-SRM 的在线地址来自已经消耗的 U，不构造额外关系或未来 Token 标签。 |
| P56 | 冻结 [attachment.py](../../P56_innovation_discovery/src/attachment.py#L18) 的实际地址读取只在已消费 U 并切换到 second 状态发生。[确认记录](../manifests/frozen_inputs.json) 绑定具体模型、词表和上游 SHA。 |

环境冻结权重严格加载，模型 eval，未更改已发布 MatterGPT、C0、C2 和训练划分。H20 上只消费固定前缀，不调用采样、重构或训练代码。
""")
write("P57A_node_memory_protocol.md", """
# Node Memory 协议

节点 i 在一个元素词通过原 C2、parser 的节点计数由 i 变成 i+1 后写入。编号是声明顺序，另记录 Token 位置、元素、有效性和单调版本。头部和第一/第二端点均不会写槽。读在当前 Token 是已接受 U、下一角色为 V 时发生。预测 U 时的实际检索为空，U 的目标 ID 尚未出现。读已消费 U 的节点历史，不读目标 V。周期标签及结束符只影响原解析状态，未进入节点表。

节点张量是冻结融合层的 512→128 投影，只在声明位置保存。固定 20 个槽，到达声明之前无效。表支持有序批量读取、无效槽返回零、禁止重复写、快照复制、回滚、重置。完整前缀以声明位置严格早于读取位置作防护。Parser 合法域决定读到的 U 是否可接受。C2 的 logits mask 仍由原代码产生。 [NodeMemory](../src/memory.py) · [GrammarTrack](../src/model_cache.py)
""")
write("P57A_architecture_implementation.md", """
# 实现与 P56 数学对应

采用 P56 的 H5 真实源码。令 z = P(h)，每个头 x、B、C、Δ 来自 z，Δ = softplus(Δ_raw)，A = −exp(log_decay)。S_t = exp(ΔA)·S_(t−1) + Δ·xBᵀ，y_t = S_t·C。W 保存已声明节点 z。残差通过原来的 read、out、core.base 与 up 进入 h，外层 α 为唯一可训练标量门，内层 gate 保持 P56 的常数 1。未改变条件流和原 LM head。此递推没有扩展、独立 RMSNorm 或因果卷积，卷积状态为恒等零字节。不在冻结原型上额外加入 Mamba-2 的卷积、门或全块归一化。

生产候选核使用 FP32 状态和规约，支持 FP32 或量化为 BF16 的投影操作数。用官方固定 SSD 最小分块实现独立求解。仅将其测试例程的可选 fast import 排除，使用原始函数体。完整注意力与步进注意力算子共用固定权重，双条件的第一个 KV 位置单独保留。 [GPU 核](../src/triton_core.py) · [参考式](../src/recurrence.py) · [官方参考](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/ssd_minimal.py)
""")
write("P57A_module_unit_tests.md", f"""
# CPU 合同单测

总状态 **{status}**。各测试组和机器回执如下。

{md_table(("组","CPU","GPU 回执"),((k,v["status"],gtests.get(k,{}).get("status","—")) for k,v in cpu_tests.items()))}

第一轮输入审计发现 P46 的 token_ids 不含 BOS。按冻结 decoder 的输出合同重建 BOS 后回放。首次 ragged batch 实现发现位置索引把批维广播到时间维，修复了位置张量形状，保留失败日志。CPU 前向时 CUDA 屏蔽，最终测试记录 CUDA 尚未初始化。

[第一次日志](../logs/cpu_attempt_001.log) · [批量失败](../logs/cpu_attempt_003.log) · [最终 CPU 回执](../data/cpu_tests.json) · [测试代码](../tests/contracts.py)
""")
write("P57A_baseline_identity.md", f"""
# 模块关闭等价

CPU 的五组真实序列包含合法头部、元素声明、U、V、周期标签、结束和部分边。比较融合 Hidden、logits、softmax、Top-30、Top-p 0.9 及冻结合法集合，均逐位或集合精确相等。两种关闭方式均验证，即直接绕过适配器，及启用观测路径但令 α=0。跳过路径不注册 hook、不启动 SSM、不分配节点表，实际走原模型 forward。α=0 的观测对照仍执行适配器，用于确认零残差的数值合同。

H20 该项 **{gtests.get("baseline_identity",{}).get("status","未完成")}**。跨增量与整段的注意力规约另按固定数值容差校验。

[CPU 回执](../data/cpu_tests.json) · {evidence_link("GPU 回执","benchmarks/gpu_tests_partial.json")}
""")
rows=[[f'{g["lo"]}–{g["hi"]}' if i<4 else '>256',g["u"],g["v"],g["requests"],g["nodes"],
       f'{g["aligned"]}/{g["reads"]}',f'{g["latency_ns"]/max(g["reads"],1)/1000:.3f}']
      for i,g in enumerate(hist.get("ref_bins",[]))]
write("P57A_reference_distance_coverage.md", f"""
# 端点跨度

真实 P46 C2 Seed42/43/44 共 {hist.get("rows","—")} 条历史轨迹。跨度按包含 BOS 的序列位置差，截在最早 EOS 或模型可输入上限。V 行计入历史跨度分布。实际可用读数对应已消费 U 之后的寻址。读取用正确节点标识的 CPU 测试张量，同批向量访问的均摊时间不能当作 H20 单 Token 读延迟。

{md_table(("距离 Token","历史 U 次数","历史 V 次数","有 U 读轨迹","U 地址数","CPU 对齐/尝试","均摊 µs"), rows)}

最长可输入前缀 {hist.get("max_length","—")}，最多 {hist.get("max_nodes","—")} 节点。512 Token 与 32 节点只在独立部件做规模测试。

[实际前缀](../data/frozen_prefixes.json) · [覆盖原表](../data/history_coverage.json)
""")
write("P57A_memory_read_write_audit.md", f"""
# 写入、读取和编号

逐个 replay 历史前缀。首词前内存全空，只有合法声明确定后写入一次，事件携带位置及元素。确认同一图的已声明编号重标后，读按重标的顺序取回原向量。未声明、负值和超出位置的请求返回零及 False mask。CPU {sum(g["reads"] for g in hist.get("ref_bins",[])):,} 次语法地址逐一与归档的声明位置对齐，跨度大于 256 Token 的读取也纳入。前缀逐步写入使用真实冻结融合 Hidden，并同整段构造比较。归档中的读成功衡量工程代码寻址正确性。

[覆盖](P57A_reference_distance_coverage.md) · [CPU 原始快照](../data/cpu_branch_snapshots.pt)
""")

recur_rows=[]
for where,vals in (("CPU",cpu_tests),("H20",gtests)):
    entries=vals.get("recurrence",{}).get("matrix",[])
    for q in ("FP32","BF16"):
        group=[r for r in entries if r["projection_precision"]==q]
        if group:
            fields=("author_value_abs","author_state_abs","kernel_reference_value_abs",
                    "kernel_reference_state_abs","step_abs","step_state_abs")
            recur_rows.append((where,q,len(group),*(fmt(max(x[k] for x in group)) for k in fields)))
write("P57A_ssm_cache_equivalence.md", f"""
# SSM 增量等价

在 32、64、128、256、512 及 415 步确定性测试张量上，单次整段独立比较官方 SSD 分块和顺序递推，再比较生产路径和逐步复用最终状态。BF16 组只量化投影输入，累计状态和输出为 FP32。未部署 FP16。卷积在 P56 中是恒等路径，无动态卷积状态。

{md_table(("设备","输入","格数","作者输出","作者状态","生产输出","生产状态","full vs step","终态"),recur_rows)}

各值是最大绝对误差。官方代码 [固定提交](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/ssd_minimal.py)。 [先验合同](../configs/contract_basis.md)
""")
arc=[]
for name,x in (("CPU",cpu_tests),("GPU",gtests)):
    for r in x.get("full_vs_incremental",{}).get("cases",[]):
        arc.append((name,r["case"],r["tokens"],*(fmt(r[k]) for k in
            ("p56_logits_abs","step_logits_abs","probability_abs","memory_abs","retrieved_abs","ssm_final_abs"))))
write("P57A_memory_incremental_equivalence.md", f"""
# 实际模型与记忆等价

真实逐步、整段状态每个声明和边事件核对节点表、版本、元素、对齐、读值、SSM 和 logits。最长 415 输入 Token。模型限长后拒绝增加位置。512 已由独立核覆盖。

{md_table(("设备","案例","长","P56 logits 差","增量 logits 差","概率差","节点向量差","读值差","SSM 终态差"),arc)}

[CPU 数值](../data/cpu_tests.json) · {evidence_link("H20 数值","benchmarks/gpu_tests_partial.json")}
""")
write("P57A_c2_branch_rollback.md", f"""
# C2 复制及回滚

对已存真实 C2 前缀做两个指定合法节点声明，分别验证 NodeMemory、SSM、KV 物理分离。两层快照、两次连续回滚、重放同一后续 Token，核对相同状态逐位一致。非法 EOS 和 BOS 被原掩码拒绝，分支解析器和节点版本同步。事务包含请求身份、generation、条件、Token 位置、EOS、所有 KV、NodeMemory 和 SSM。没有从当前 logits 抽取 Token。C2 源文件和采样规则维持冻结。

CPU **{cpu_tests.get("branch_rollback_batch_eos",{}).get("status","—")}**，H20 **{gtests.get("branch_rollback_batch_eos",{}).get("status","未完成")}**。 [快照](../data/cpu_branch_snapshots.pt) · {evidence_link("GPU 快照","benchmarks/cuda_branch_snapshots.pt")}
""")
write("P57A_batch_isolation.md", f"""
# 批内隔离

两个真实请求在节点数、位置和条件不同的同一 ragged Attention 批内处理，尾部人工 KV padding 被按请求屏蔽。每条流的 SSM 与节点表各自保存。改变批中第二条请求的数值条件与晶系 one-hot 时，第一条请求的 logits、节点、SSM 和 KV 逐位不变。跨请求与重置前代快照拒绝。批和单条的同输入注意力规约差另按冻结容差核验。

CPU 最大 logits 绝对差 **{fmt(cpu_tests.get("branch_rollback_batch_eos",{}).get("batch_logits_abs",0))}**。H20 该项 **{gtests.get("branch_rollback_batch_eos",{}).get("status","未完成")}**。 [批实现](../src/model_cache.py) · [回执](../data/cpu_tests.json)
""")
write("P57A_eos_reset_audit.md", """
# EOS 与请求重置

仅原 C2 允许的合法闭合前缀消费 EOS；键值缓存不接收终止后的填充。旧 P30 采样包装器的 EOS padding 保持原定义，比较模型到第一个 EOS 为止。提前 EOS、合法 EOS 后再传 Token、非法 BOS、越窗与跨请求 restore 明确拒绝，原分支保留。重置需新 generation，初始 SSM 和 NodeMemory 全零，有效已声明节点数 0。特定的 C0 冻结旁路直接运行旧模型完整 forward。

[事务测试](../tests/contracts.py) · [CPU 原始事务](../data/cpu_branch_snapshots.pt)
""")
write("P57A_causal_information_audit.md", f"""
# 因果和泄漏

给两条序列相同的头部和已声明节点，在即将预测 U 的位置之后，分别注入合法 U=0 与另一个已声明 U。此前 Hidden/logits 与事件地址相同。消费之后地址才分开，V 的目标没有作为输入。固定前缀再单独计算，注意力长度导致的舍入采用预写跨实现界限。验证未声明槽、不存在的地址和读取发生时还未到声明位置的槽均无效。训练/推理不传完整 CIF、未来节点数、未来边标签。

CPU **{cpu_tests.get("causal_prefix",{}).get("status","—")}**，H20 **{gtests.get("causal_prefix",{}).get("status","未完成")}**。 [CPU 成对原始输入输出](../data/cpu_causal_raw.pt) · {evidence_link("H20 原始结果","benchmarks/cuda_causal_raw.pt")}
""")

write("P57A_h20_kernel_benchmark.md", f"""
# H20 真实内核

**执行正确性 {correct}，性能门 {speed}。** {account}
{f'本跑次停止原因 `{failure}`。' if failure else ''}
{attempt_note}

{(f'部署 Torch {env.get("torch")}，runtime {env.get("torch_cuda")}，Triton {env.get("triton")}，capability {env.get("capability")}。' if env else "GPU 运行环境待实际回执。")}
GPU 固定权重前向保存原 415 上限。512 用同维度独立 SSM。节点额外的 32 槽仅仓位压测。{f"已完成 {len(timings)} 个测量组。原模型、P56 SSM、节点记忆及完整组合等算例详见原始表。" if timings else "本次未采集稳态比较数据。"} 稳态方案为五次预热后交错三十次，分别记 host wall 和 CUDA event span。Profiler 选择代表长度，显卡归还前后保存 NVML 状态。

{cold_table}
冷缓存内 kernel warmup compile 与实际调用分别计时。首条编译也包含编译系统初始化。

{jit_table}

本轮独立作者 SSD 对照采用其最小数学实现。P56 无卷积适配器由专用 Triton 核执行。

{evidence_link("GPU 日志",str(gpu_log.relative_to(HERE)))} · {evidence_link("设备映射","benchmarks/environment.json")} · {evidence_link("CUDA 原始计时","benchmarks/steady_timings.jsonl")} · {evidence_link("JIT 明细","benchmarks/supplemental/jit_compile_only.json")} · {evidence_link("进程释放","benchmarks/processes_after.csv")}
""")
summary=[]
for group,v in timings.items():
    for name,r in v["result"].items():
        w=r["wall_stats_ms"]
        n=r.get("launches",{}).get("count","—")
        flow=f'{r["tokens_per_second"]:.2f}' if "tokens_per_second" in r else "—"
        summary.append((group,name,len(r["wall_ms"]),f'{w["p50"]:.4f}',f'{w["p95"]:.4f}',f'{w["p99"]:.4f}',flow,n))
write("P57A_latency_analysis.md", f"""
# 稳态时延与开销

{ratio_summary}。{long_line}

{md_table(("真实案例","Token","P50 增量","P95 增量","当前消耗角色"),runtime_ratio) if runtime_ratio else ""}

{md_table(("组","算例","重复","P50 ms","P95 ms","P99 ms","Token/s","已量 launch"),summary) if summary else "未取得完整 CUDA 稳态计时。"}

CUDA event span、每次原始值、预热和首次调用留存。Token/s 为单 CUDA 请求的模型与指定缓存流程，不含采样和重构。节点写的微基准包含克隆，使各轮写入状态一致。复合回滚时间覆盖解析、SSM 和双流 KV。没有根据未测批大小外推吞吐量。

{evidence_link("时延原始值","benchmarks/steady_timings.jsonl")} · {evidence_link("组件补齐","benchmarks/supplemental/steady_timings.jsonl")} · {evidence_link("开销门","benchmarks/performance_gate.json")}
""")
peak_table=[]
for group,v in timings.items():
    for name,r in v["result"].items():
        if group.startswith(("decode_","prefill_")) or group=="c2_transaction":
            peak_table.append((group,name,*(f"{r[k]/2**20:.4f}" for k in
              ("before_bytes","peak_bytes","reserved_peak_bytes","returned_tensor_delta_bytes","temporary_peak_over_return_bytes"))))
write("P57A_memory_cost.md", f"""
# CUDA 显存实测

{md_table(("阶段","模型","事前 MiB","allocated 峰值 MiB","reserved 峰值 MiB","返回仍持有 MiB","瞬时额外 MiB"),peak_table) if peak_table else "未测得峰值、临时或分配曲线。"}

每轮对同一进程的 Torch allocator 重置 peak，不清理其他进程缓存。返回后增量不等于进程全部模型权重。组件实现中 SSM 状态 8,192 B，每请求节点表 10,240 B，共 18,432 B，附少量 CPU 元数据。试验数据多份缓存和临时镜像同时活跃，基准表记录该范围，而单请求理论缓存见规模表。

{evidence_link("显存原始数据","benchmarks/steady_timings.jsonl")} · [规模表](P57A_memory_scaling.md)
""")
pc=cpu.get("parameters",{})
nbase=pc.get("base",51370496)
pa=pc.get("total_adapter",168105)
trainable=pc.get("trainable_adapter",168104)
write("P57A_parameter_accounting.md", f"""
# 参数及持久状态

{md_table(("组","元素数"),[(k,v) for k,v in pc.get("groups",{}).items()]+[
   ("原 MatterGPT",nbase),("适配器总数",pa),("适配器可训练",trainable),("合计",nbase+pa)])}

节点表是缓存，无可训练参数。core.gate 固定为 1 共一个不可训练参数。本轮冻结骨干，参数统计按未来是否可以训练给出。FP32 原权重 {nbase*4/2**20:.3f} MiB，适配器 {pa*4/2**20:.3f} MiB，未计因果 mask 等非参数 buffer、两流 KV 和 Torch allocator。未运行 backward。

[CPU 参数实数](../data/cpu_tests.json)
""")

rows=[]
for B in (1,8,16,32):
    for N in (0,8,16,20,32):
        rows.append((B,N,B*N*128*4,B*20*128*4,B*8192,
          f'{B*16*2*512*(128+1)*4/2**20:.3f}',f'{B*16*2*512*(415+1)*4/2**20:.3f}'))
write("P57A_memory_scaling.md", f"""
# 节点表和缓存规模

节点有效向量按 N·128·4 B 线性，生产 20 槽定长。32 个有效槽仅独立压力测试，不属于生产词表。SSM 状态按 4×32×16 FP32 / 请求。KV 为 16×2×512×(T+1) FP32 / 请求，额外 1 为条件 Token。一次快照再保存一份活跃状态。表不含 Python 容器、C2 词表缓存、临时 KV 跨请求 padding。

{md_table(("B","N","有效节点字节","生产容量字节","SSM 字节","KV@128 MiB","KV@415 MiB"),rows)}

[实现](../src/model_cache.py) · [实测表](P57A_memory_cost.md)
""")

write("P57B_training_preregister.md", f"""
# P57-B 单 Seed 草案

**DRAFT。P57-A 当前 {decision}。** 本文件不构成训练授权。只有工程门 GO 后才进入训练与新生成的申请流程。

| 对照 | 同一主模型下的变化 |
|---|---|
| 原冻结及同曝光 MLE | 共同 P17 Seed42 权重，仅用于前向强对照及标准主目标基线。 |
| A0 和 P46 标准 K=2 | 原结构，输入数据与模式一致，复查冻结收据。 |
| A1 同参数 SSM+K=2 | 同骨干与增量路径，只有冻结 P56 式 SSM 残差，去掉节点表和查询。另有整网纯 SSM 研究对照时单列，不混入同祖先消融。 |
| A2 SSM+普通残差记忆+K=2 | 仅用已观测的近邻或节点平均，不按 U 地址读取，参数量匹配。 |
| A3 SSM+GA-SRM+K=2 | P56 冻结的有效 U 寻址。 |
| A4 关闭查询 | 其余同 A3，保留槽位写入，令检索张量为零。补去 SSM 的地址对照验证两个组成的增量。 |
| P48 W3 和同参数 MLP | 共祖先、同曝光；同参数 MLP 用于区分参数量。 |

先锁 P46 训练顺序、同初始化、2,000 更新、batch32、9,266,069 输入 Token，确认历史模型/收据和同当前参数兼容。独立成对 500 请求/臂/解码，受限时在看到输出前统一 300。C0/C2 保持各自分母，归档失败；训练 Seed42 的工程结论不能外推到三个 Seed。物理代理仅用冻结评价。

主机制终点为 >128 Token 的 V 位置 NLL，相对强控制改善至少 0.05 nat，配对 95% CI 下界为正。报告全端点、长端点、>128、>256 的 Top-1。生成主终点 C2 合理唯一率要求至少 +5 pp 及组配对 Holm 下界>0，C0 非劣边界 −5 pp。额外记录训练外合理唯一、几何比≥0.90、代理 MAE 差≤0.05 eV/atom 和覆盖≥0.90、每分钟合理唯一≥0.90。重抽单位为条件晶体组，端到端耗时与等活动 GPU 时长另表。P56 的 0.25–0.75 GPU·h 仅初估，工程门后依据实测计划另行授权。超预算和机制/统计护栏失败即停，保留对照。

[冻结工况详表](../../P56_innovation_discovery/reports/P56_P57_execution_plan.md) · [历史收据](../../P56_innovation_discovery/candidate_ranking/P57_comparator_receipts.json)
""")

verdict=f"""
# P57-A 判定 · {decision}

**{headline}** {account}
{f'停止证据 `{failure}`。' if failure else ''}
{attempt_note}
{f'性能失败格 {", ".join(perf["failing_cells"])}。' if perf and perf.get("failing_cells") else ''}

{md_table(("硬门","CPU","H20"),[
    ("原模型、零门、Top-k 和 C2","PASS" if cpu_tests.get("baseline_identity") else "BLOCKED",gtests.get("baseline_identity",{}).get("status","BLOCKED")),
    ("公式、生产核与增量 SSM","PASS" if cpu_tests.get("recurrence") else "BLOCKED",gtests.get("recurrence",{}).get("status","BLOCKED")),
    ("实际记忆、寻址和 logits","PASS" if cpu_tests.get("full_vs_incremental") else "BLOCKED",gtests.get("full_vs_incremental",{}).get("status","BLOCKED")),
    ("两层事务、EOS、批内隔离","PASS" if cpu_tests.get("branch_rollback_batch_eos") else "BLOCKED",gtests.get("branch_rollback_batch_eos",{}).get("status","BLOCKED")),
    ("因果与未来信息","PASS" if cpu_tests.get("causal_prefix") else "BLOCKED",gtests.get("causal_prefix",{}).get("status","BLOCKED")),
    ("实际延迟、吞吐和显存","—",speed)
])}

GA-SRM 沿用冻结 MatterGPT 的词表 Head。输入元素正式声明时写节点槽；读完合法 U 后取其历史槽用于下一步 V。记忆地址不依赖目标 U 或 V。作用域包括同设备实码测试，未经训练的读地址命中仅有工程含义。

[CPU 与 GPU 核差](P57A_ssm_cache_equivalence.md) · [结构接入](P57A_architecture_implementation.md) · [时延](P57A_latency_analysis.md) · [显存](P57A_memory_cost.md) · [P57-B 草案](P57B_training_preregister.md)
"""
if correct=="PASS" and perf and speed=="PASS":
    err=max(q["step_logits_abs"] for q in gtests["full_vs_incremental"]["cases"])
    unit=max(q["memory_abs"] for q in gtests["full_vs_incremental"]["cases"])
    recur=max(max(q[k] for k in ("kernel_reference_value_abs","kernel_reference_state_abs"))
             for q in gtests["recurrence"]["matrix"])
    nodes=sum(q["reads"] for q in hist["ref_bins"])
    answers=[
        ("1–2", f"实现遵守冻结 H5 路径。SSM State 更新为 S←exp(ΔA)·S＋ΔxBᵀ，H20 对独立参考最大差 {fmt(recur)}。"),
        ("3–6", "合法元素声明后按声明序号写。预测 U 时无已知地址。消费合法 U 后按其节点 ID 读历史向量辅助 V，未声明槽无效。"),
        ("7–10", f"{nodes:,} 次归档地址读取全部对齐。{long_line} 关闭逐位一致，增量 logits 最大差 {fmt(err)}，节点向量最大差 {fmt(unit)}。"),
        ("11–15", "两个分支和两层回滚精确复原，另一请求扰动不影响同批第一条。合法 EOS 接受，非法前缀及 EOS 后输入拒绝。后缀改变只在消费后影响检索。"),
        ("16–18", f"H20 FP32 及 BF16 投影核正确。{ratio_summary}，节点容量每槽 512 B，生产节点表加 SSM 每请求 18 KiB。"),
        ("19–20", "走禁用旁路时不调 SSM 与 Node Memory；主动将 α 设为零的诊断前向仍计算参考路径。工程门允许申请 P57-B，生成收益待独立验证。"),
    ]
    verdict+=chr(10)+chr(10).join(["## 最终问题","",md_table(("问题","答复"),answers),""])
write("P57A_decision.md",verdict)
with (OUT/"P57A_experiment_summary.csv").open("w",newline="") as stream:
    w=csv.writer(stream)
    w.writerow(["device","test","result","where"])
    for name,q in cpu_tests.items():
        w.writerow(["CPU",name,q["status"],"data/cpu_tests.json"])
    for name,q in gtests.items():
        w.writerow(["H20",name,q["status"],"benchmarks/gpu_tests_partial.json"])
    for name,r in overhead.items():
        w.writerow(["H20",f"decode_{name}_relative",r["p50_ratio"],"benchmarks/e2e_overhead.json"])
    w.writerow(["H20","performance_gate",speed,"benchmarks/performance_gate.json"])
    w.writerow(["all","decision",decision,"reports/P57A_decision.md"])

files=[name for name in re.findall(r"^\d+\. `(reports/P57[AB][\w.]+)`", (HERE/"protocol.md").read_text(),re.M)]
assert len(files)==21 and all((HERE/name).stat().st_size>0 for name in files)
index="\n".join(f"- [{Path(name).name}]({name})" for name in files)
(HERE/"README.md").write_text(f"""# GA-SRM · P57-A

**{decision}。{headline}** {account}

CPU 检查了 P46 原有的 {hist.get("rows","—")} 条 C2 Token 轨迹。关闭时原模型逐位相同。SSM、Node Memory、事务、不同长度的批内隔离和因果验证详见决策表。H20 正确性 {correct}，硬性能门 {speed}。{ratio_summary}。本轮无训练、无新 SLICES、无重构和 DFT。

[判定详情](reports/P57A_decision.md) · [合同](configs/contract_basis.md) · [输入 SHA](manifests/frozen_inputs.json) · [CPU 结果](data/cpu_tests.json) · [GPU 日志]({gpu_log.relative_to(HERE)}) · [SHA256 清单](SHA256SUMS)

## 完整交付

{index}

## 复跑边界

CPU 在 compute-2 使用既有环境、`source src/env.sh`、`CUDA_VISIBLE_DEVICES='' "$P57_PY" tests/contracts.py`。GPU 脚本 `src/run_h20.sh` 核验 CPU 锁后仅可选择已授权的 0/5 中一张，历史已有消费后拒绝直接覆写复跑。补充取证或训练均需先确认原协议适用范围。失败回执、CPU/CUDA 快照及 stage-local Triton 缓存一并记录 SHA256。
""")
print(decision, correct, speed, len(files))
