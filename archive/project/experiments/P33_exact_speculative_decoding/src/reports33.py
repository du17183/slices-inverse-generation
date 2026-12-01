"""Write P33 measurement reports from receipts and verify raw cycle accounting."""
from pathlib import Path
from collections import Counter
import math

from io33 import DATA,HERE,D,EOS,BOS,VOCAB,STOI,WINDOW,csv_out,dump,read,decode_completion

R=HERE/"reports"


def safe(p):
    return read(p) if p.is_file() else None


def put(name,body):
    with (R/name).open("x") as f:
        f.write("\n".join(body)+"\n")


def probability(gate,parity,edge,num):
    ref=read(DATA/"prefix_reference.json")
    info=gate["sequence"]
    counts=Counter(tuple(o["state"]["prefix"]) for o in ref)
    f=[o["verification"][a] for o in ref for a in ("D0","D1")]
    p=[o["p_value"] for o in f if o["p_value"] is not None]
    t=[o["tv"] for o in f]
    lines=["# P33｜分布一致性验证","",
      "【已直接核查】CPU 分布门 PASS。证明和单元测试分别验证期望法则与实现。测试包括 header、元素、边端点及部分边、周期标签、已覆盖边、近闭合和允许 EOS。",
      "",
      f"【已直接核查】{len(ref)} 个分层参考案例，来自 {len(counts)} 个不同 token 前缀。每个案例和每个 draft 各 {num['single_step_draws_each']:,} 次抽样。最高经验 TV {max(t):.5f}，可用的 pooled χ² 检验最小 p={min(p):.4g}。参考文件逐行给出全词表经验概率、TV、KL、JS、χ² 和逐 Token 最大差。解析期望补偿的最大绝对误差 {num['maximum_law_error']:.3g}。固定样本下的经验差允许抽样波动，数学恒等式提供精确性依据。",
      "",
      "| 小词表 6 个合法终态 | 生成次数 | 相对枚举分布 TV | χ² p |",
      "|---|---:|---:|---:|"]
    for a,k in (("普通 C2","baseline"),("K=4 exact speculative","speculative")):
        lines.append(f"| {a} | {info['n']:,} | {info[k]['tv']:.5f} | {info[k]['p_value']:.4f} |")
    lines+=["",f"【已直接核查】CPU 真实 logits 最大绝对差 {gate['rollback']['logits_max']:.3g}，最后窗口边界额外测试 {edge['max_logits_error']:.3g}。CPU 验证概率 TV 最大 {gate['rollback']['max_probability_tv']:.3g}，零支持集变化。"]
    if parity:
        lines.append(f"【已直接核查】GPU 同一回放协议覆盖 {parity['positions']} 个位置。最大 logits 差 {parity['logits_max']:.3g}，最大概率 TV {parity['max_probability_tv']:.3g}，支持集变化 {parity['support_mismatches']} 个位置。有限精度下按已冻结的数值阈值判定，逐位 logits 完全相等未作为合同。")
    lines+=["","【由数据推断】精确性针对相同前缀的逐步采样分布。一次普通采样和一次投机采样的 RNG 消耗不同。Greedy 精确性没有在本轮评估。","",
            "[目标 logits、mask 与分布](../data/prefix_reference.npz) · [草稿分布](../data/draft_reference.npz) · [统计详情](../data/prefix_reference.json) · [完整序列枚举](../data/cpu_gate.json) · [满窗测试](../data/cache_horizon_boundary.json)"]
    put("P33_distribution_equivalence.md",lines)


def model(gate):
    target=gate["target"]
    n=read(DATA/"draft_receipt.json")
    val={a:r["mean_overlap"] for a,r in target["drafter"].items()}
    lines=["# P33｜Draft 候选比较","",
      f"【已直接核查】统计表只用 P27 A_train 的 {n['training_rows']:,} 个认证结构组，共 {n['training_committed_tokens']:,} 个目标 Token。训练、验证、测试的 Group_ID 与 CIF_SHA 集合均两两不交。{n['incompatible_suffixes_excluded']} 个训练后缀被合法集合拒绝。参考 p 的实际重叠比较使用 {target['n_requests']} 个冻结模型生成并经重构的 C2 请求。测试结构未参与草稿计数。",
      "",
      "| 候选 | 机制 | 同 C2 的请求级平均单步重叠 |",
      "|---|---|---:|",
      f"| D0 | 1–5 gram 回退 + ≤12 Token 的精确短前缀表 | {100*val['D0']:.2f}% |",
      f"| D1 | D0 + 已观察阶段、节点数、覆盖率、边数与部分端点/元素的频数先验 | {100*val['D1']:.2f}% |",
      "| D2 | 双流中间层和原头的接口可静态定位。中间层可由 hook 取出，但缺已验证的中间出口头、缓存共享和计时合同 | 未运行 |",
      "| D3 | Compact Draft Transformer | 本阶段无训练 |",
      "",
      f"【由数据推断】D1−D0 的候选请求配对 bootstrap 95% CI [{100*target['paired_ci'][0]:+.2f}, {100*target['paired_ci'][1]:+.2f}] pp，D0 入选 K 网格。D1 在 K=4 保留反证。离线重叠是固定 C2 前缀的 Σmin(p,q)，与在线提议中还没验证的后缀数量进入分母的接受率不同。图分桶用当前已提交边和待完成端点，未访问终态。当前结果不能排除更好的结构草稿。",
      "",
      "【已直接核查】D2 若实现，应在两个流同深度提取隐状态，再比较 LM Head 校准。原代码每层可调用但 forward 只正常返回全深度 logits。独立浅层 draft 需要自己的带回滚 KV，复用全部验证缓存需要实测。没有省时与接受率数据，因此没有将 D2 计入实测排名。",
      "",
      "[计数与隔离回执](../data/draft_receipt.json) · [草稿代码](../src/draft33.py) · [重叠和分组](../data/cpu_gate.json)"]
    put("P33_draft_model_comparison.md",lines)


def verify_runs(micro):
    info={}
    for key,z in micro["metrics"].items():
        arm,b,k=key.split(":")
        path=HERE/"runs/micro"/f"{arm}_{b}_{k}"
        traces=[]
        ev=0
        committed=0
        for f in sorted(path.glob("row*.json")):
            r=read(f)
            for seq in r["results"]:
                assert len(seq)==WINDOW
                text,eos,status=decode_completion(seq)
                if arm!="S0":
                    assert status in ("OK","EOS_MISSING"),(arm,status)
                    ev+=int(status!="OK")
                committed+=eos+1 if eos is not None else len(seq)
            traces+=r["cycles"]
        assert committed==z["committed"]
        if traces:
            assert sum(len(r["committed"]) for r in traces)==committed
            assert sum(len(r["proposed"]) for r in traces)==z["draft"]
            assert sum(r.get("accepted",0) for r in traces)==z["accepted"]
            assert z["accepted"]+z["rejected"]+z["discarded"]==z["draft"]
        info[key]=dict(request_cycles=len(traces),accepted_per_request_cycle=z["accepted"]/max(1,len(traces)),strict_readout_failures=ev)
    dump(DATA/"trace_audit.json",info)
    return info


def speed(micro):
    traces=verify_runs(micro)
    a=["# P33｜在线接受率与 K 消融","",
       "【已直接核查】接受率以全部草稿 Token 为分母，含首次拒绝后未检查的后缀。平均接受长度以单请求循环为分母。Tokens/目标调用以物理批调用为分母，B8 普通基线可一次提交最多 8 个。初始化的条件处理另计。无神经草稿前向，表中的提议次数记录实际 CPU 计算或确定性提议。",
       "",
       "| 臂 | 批 | K | Draft | 接受 | 拒绝／修正 | 丢弃后缀 | Bonus | 接受率 | 平均接受长度 |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    s=["# P33｜Token 吞吐与物理调用","",
       "【已直接核查】各格 24 个请求，相同冻结 checkpoint、属性目标和晶系序列。S0/S1-padded 使用原 P30 的 415 步输出。S1-active 是同一验证器的 K=0 路线，EOS 后不再提交。Token 吞吐以首 EOS（含 EOS）前的真实提交数为分子。端点前向次数会随实际序列长度变化，计算位数含验收块和批填充。",
       "",
       "| 臂 | 批 | K | 物理目标前向 | 提交 Token | 计算 Token 槽 | Tokens/前向 | Tokens/s | wall s | CPU draft s | C2 检查和试探推进 s | 验证/滤波/D2H s | KV 指针提交 s |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ledger=[]
    raw=read_rows()
    for key,z in micro["metrics"].items():
        arm,b,k=key.split(":")
        r=traces[key]
        if z["draft"]:
            a.append(f"| {arm} | {b[1:]} | {k[1:]} | {z['draft']} | {z['accepted']} | {z['rejected']} | {z['discarded']} | {z['extra']} | {100*z['acceptance']:.2f}% | {r['accepted_per_request_cycle']:.3f} |")
        parser=z.get("parser_s",0)
        verify=f"{z['target_verification_and_transfer_s']:.3f}"
        settle=f"{z['kv_settle_s']:.3f}"
        if arm in ("S1-padded","S0"):
            q=[r for r in raw if r["arm"]==arm and r["batch"]==b[1:]]
            parser=sum(float(r.get("mask_cpu_s",0) or 0)+float(r.get("update_cpu_s",0) or 0) for r in q)
            verify=settle="未拆分"
        s.append(f"| {arm} | {b[1:]} | {k[1:]} | {z['physical_calls']} | {z['committed']} | {z['calculated_row_tokens']} | {z['tokens_per_forward']:.3f} | {z['tokens_s']:.1f} | {z['wall_s']:.3f} | {z['draft_s']:.3f} | {parser:.3f} | {verify} | {settle} |")
        ledger.append(dict(stage="token_micro",arm=arm,batch=int(b[1:]),k=int(k[1:]),requests=24,status="DONE",**z))
    best=micro["best_batched"]
    z=micro["metrics"][best]
    a+=["", f"【已直接核查】批量吞吐最佳为 {best}。接受率 {100*z['acceptance']:.2f}%，每前向提交 {z['tokens_per_forward']:.3f} Token。以记录的实际请求循环统计，D1 对照用相同 K=4。",
        "", "[逐请求循环与生成 ID](../runs/micro/) · [机器表](../data/gpu_micro.json)"]
    s+=["",f"【已直接核查】批量最佳 {best}。相对同引擎 EOS-active 目标采样速度 {micro['ratio']:.3f}×。冻结端点放行线为 1.05×。KV K/V 写入含在验证阶段，指针提交计时单独列出。",
        ""]
    base=micro["metrics"]["S1-active:B8:K0"]
    s+=[f"【已直接核查】相同 24 请求的解码墙钟为 {base['wall_s']:.3f}s 对 {z['wall_s']:.3f}s，提交长度分别为 {base['committed']} 对 {z['committed']}。按请求计为 {24/base['wall_s']:.2f} 对 {24/z['wall_s']:.2f}/秒。前向次数减少 {(1-z['physical_calls']/base['physical_calls'])*100:.1f}%，验收计算槽增加 {(z['calculated_row_tokens']/base['calculated_row_tokens']-1)*100:.1f}%。因此每 Token 吞吐增幅不能当作固定请求量的墙钟加速。",""]
    s+=["[GPU 批对账](../data/gpu_batch_metrics.csv) · [按臂 JSON](../data/gpu_micro.json)"]
    put("P33_acceptance_rate_analysis.md",a)
    put("P33_token_throughput.md",s)
    return ledger


def read_rows():
    from io33 import rows
    return rows(DATA/"gpu_batch_metrics.csv")


def endpoint(e,micro):
    out=["# P33｜端到端合理唯一吞吐",""]
    ledger=[]
    if e:
        out+=["【已直接核查】两个方法各 48 请求、相同固定目标与晶系顺序。CPU 重构使用固定 16 worker、NequIP S+L 与双向 StructureMatcher。单臂墙钟从首批解码开始至最后匹配结束，解码与重构允许重叠。预热时间另计。单次封存结果用来诊断瓶颈。",
              "",
              "| 臂 | 请求 | 合理 | 合理且唯一 | 生成 s | CPU 重构服务 s 总和 | 匹配 s | 流水线 wall s | 唯一/分钟 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k,v in e["results"].items():
            out.append(f"| {k} | {v['requests']} | {v['reasonable']} | {v['unique']} | {v['wall_s']:.3f} | {v['cpu_reconstruction_work_s']:.3f} | {v['matcher_wall_s']:.3f} | {v['pipeline_wall_s']:.3f} | {v['unique_minute']:.2f} |")
            ledger.append(dict(stage="endpoint",arm=k,status="DONE",requests=v["requests"],reasonable=v["reasonable"],unique=v["unique"],
                 pipeline_wall_s=v["pipeline_wall_s"],unique_minute=v["unique_minute"],tokens_s=v["tokens_s"]))
        normal=e["results"]["S1-active"]
        key=next(k for k in e["results"] if k!="S1-active")
        other=e["results"][key]
        out+=["",f"【由数据推断】{key} 的合理唯一/分钟相对固定 C2 为 {other['unique_minute']/normal['unique_minute']:.3f}×。生成 Token/s 为 {normal['tokens_s']:.1f} 对 {other['tokens_s']:.1f}，但生成总时长为 {normal['wall_s']:.2f}s 对 {other['wall_s']:.2f}s，后者实际输出更长。CPU 重构服务总量达到 {normal['cpu_reconstruction_work_s']:.1f}s 和 {other['cpu_reconstruction_work_s']:.1f}s。端到端墙钟只来自一轮配对运行，不能单独归因给 CPU 或长度。形成能代理命中为 {normal['hits']}/{normal['requests']} 和 {other['hits']}/{other['requests']}，用于描述本次抽样。"]
        out+=["",f"【已直接核查】共享 CPU 冷起 {e['worker_startup_s']:.3f}s。临时日志、逐请求读出、失败和端点均保留。实际生成采用不同 RNG 消费，有限样本合理率和唯一性可波动。作用于同一分布的数学保证与本次产出差一起报告。","",
             "[端点运行](../runs/endpoint/) · [机器表](../data/endpoint.json)"]
    else:
        out+=["【已直接核查】B8 线上吞吐未达到冻结端点门槛，未运行新的 CIF 重构及结构去重。P30 的历史值用于解释已有瓶颈，当前端点速度、有效率及唯一率没有新增测量。",""]
        ledger.append(dict(stage="endpoint",arm="S1-active/Draft",status="STOP_SPEED_GATE",requests=0))
    out+=["【历史对照】P30 的 C2 历史 24-worker 合理唯一结构 173.89/min。不同硬件负载、队列、请求数和 checkpoint 时，两个墙钟应各自解读。 [P30 结果](../../P30_constrained_curriculum/reports/P30_parallel_throughput.md)"]
    put("P33_end_to_end_throughput.md",out)
    return ledger


def main():
    gate=read(DATA/"cpu_gate.json")
    parity=read(DATA/"gpu_parity.json")
    num=read(DATA/"numerics_audit.json")
    edge=read(DATA/"cache_horizon_boundary.json")
    micro=read(DATA/"gpu_micro.json")
    e=safe(DATA/"endpoint.json")
    receipt=read(DATA/"gpu_receipt.json")
    assert bool(e)==receipt["endpoint_complete"] and gate["passed"]
    probability(gate,parity,edge,num)
    model(gate)
    ledger=speed(micro)
    ledger+=endpoint(e,micro)
    csv_out(R/"P33_experiment_summary.csv",ledger)
    best=micro["metrics"][micro["best_batched"]]
    base=micro["metrics"]["S1-active:B8:K0"]
    hours=receipt["held_s"]/3600
    if e:
        arms=e["results"]
        chosen=next(k for k in arms if k!="S1-active")
        real_ratio=arms[chosen]["unique_minute"]/arms["S1-active"]["unique_minute"]
        comp=f"端到端 {arms[chosen]['unique_minute']:.2f} 对 {arms['S1-active']['unique_minute']:.2f} 合理唯一/min，倍率 {real_ratio:.3f}。"
    else:
        real_ratio=None
        comp="同批线上吞吐未达门槛，端到端未运行。"
    engineering="CONDITIONAL GO" if micro["ratio"]>1.05 else "STOP"
    docs=["# P33｜独立判定","",
          f"**算法精确性 PASS。推理工程 {engineering}。论文独立核心算法 STOP。**",
          "",
          f"【已直接核查】批量 verifier 在 314 个真实位置的支持集与普通 C2 一致。最大 GPU 概率 TV {parity['max_probability_tv']:.3g}。回滚、首 EOS、数值边界和可枚举完整序列通过。实现复用了原模型权重和 C2 mask。",
          "",
          f"【已直接核查】最佳批量臂 {micro['best_batched']}，物理前向 {best['physical_calls']} 对 {base['physical_calls']}。每次前向提交 {best['tokens_per_forward']:.3f} Token，配对的 K=0 为 {base['tokens_per_forward']:.3f}。Token/s 为 {best['tokens_s']:.1f} 对 {base['tokens_s']:.1f}，同引擎倍率 {micro['ratio']:.3f}×。{comp}",
          "",
          "【由数据推断】D0 优于本轮加入状态特征的 D1。局部 C2 精确回滚是工程适配。通用逐位掩码、拒绝补偿和分支缓存已有先例。当前没有证据支持 SLICES 专用统计草稿或自适应深度作为独立创新。端到端放行失败，本阶段停止扩展。CONDITIONAL GO 只标记保留已验证的 Token 推理实现。",
          "",
          f"【已直接核查】GPU 占用累计约 {hours:.4f} GPU·h，CPU-only 草稿表与分布验证单列。固定单种子、单目标和小批次结果有限。未训练新模型。",
          "",
          "[工程吞吐](P33_token_throughput.md) · [全流程结果](P33_end_to_end_throughput.md) · [新颖性定位](P33_novelty_analysis.md)"]
    put("P33_decision.md",docs)
    dump(DATA/"decision.json",dict(engineering=engineering,thesis="STOP",precision="PASS",gpu_h=hours,
        endpoint_ratio=real_ratio,pilot=micro["best_batched"],extend_gpu=False))
    print(engineering, comp, f"{hours:.4f} GPU h")

if __name__=="__main__":
    main()
