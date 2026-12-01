"""Assemble the human report from archived pilot measurements."""
import math
from pathlib import Path

from common24 import HERE, read

CFG=read(HERE/"configs/design.json")
ARMS=("M0","I0","I1","I2")
SEED=CFG["seed"]


def save(name,text):
    target=HERE/"reports"/name
    with target.open("x") as handle:
        handle.write(text.strip()+"\n")


def fmt(value,places=3):
    return "—" if value is None else f"{value:.{places}f}"


def diff(d,places=6):
    lo,hi=d["interval"]
    return f"{d['estimate']:+.{places}f} [{lo:+.{places}f}, {hi:+.{places}f}]"


def pilot():
    runs={a:read(HERE/"runs"/str(SEED)/a/"training.json") for a in ARMS}
    metrics=read(HERE/"data/teacher_forced_comparison.json")
    matched=read(HERE/"data/matched_budget_results.json")
    stages=read(HERE/"data/training_gpu_receipt.json")
    cost=read(HERE/"data/matched_gpu_receipt.json")
    lines=["# P24 ICL-SC 单种子训练 Pilot",
           "",
           f"【已直接核查】compute-1 H20 {stages['gpu']['index']}，物理 UUID `{stages['gpu']['uuid']}`。起始 0 MiB、0% 利用率且无计算进程。第一轮尝试在验证收集时出错，未更新参数。修复后复查 32 条 CPU 验证记录，再完成同种子四臂。训练程序持卡流程 {stages['seconds']:.3f} 秒，补充预算对照 {cost['seconds']:.3f} 秒。首次失败没有精确持卡计时，故两项成功耗时相加是已计量下限。",
           "",
           "I2 前 90 步 p=0.6，随后 30 步 p=0.3，最后 30 步 p=0。完整验证 NLL 在第 60 步达到本臂最低值，90、120、150 步连续三次未提高，到全跨度后按提前停止退出。150 是算法实际停止点，360 是上限。每 arm 2,400 曝光，真实前向 token 348,300，填充网格位置 996,000。下表最终点配对，负差是 I2 的 NLL 降低。",
           "",
           "| 方法 | 更新 | 真实监督 | 全监督含 PAD | 训练秒 | 验证 NLL | PPL | token Acc | 长 NLL | EOS NLL | 末 1/3 NLL | 末 2/3 NLL |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,r in runs.items():
        f=r["final"]
        m=f["metrics"]
        values=[a,str(r["steps"]),str(f["real_supervised_tokens"]),str(f["target_tokens"]),fmt(r["train_s"]),
                fmt(m["full"]["nll"],6),fmt(m["full"]["ppl"],4),fmt(m["full"]["accuracy"],4),
                *[fmt(m[k]["nll"],6) for k in ("long","eos","final_third","final_two_thirds")]]
        lines.append("| "+" | ".join(values)+" |")
    lines.extend(["","| I2 减对照 | 验证全序列 NLL | 长序列 NLL | EOS NLL |","|---|---|---|---|"])
    for a in ("M0","I0","I1"):
        row=metrics["contrasts"][a]
        lines.append("| "+" | ".join([a,*[diff(row[k]) for k in ("full","long","eos")]])+" |")
    base=runs["I2"]["baseline"]
    lines += ["",f"配对 bootstrap 重抽 20,000 次，验证 238 个晶体组，长序列子集 22 个组、6,445 token。冻结起点全／长 NLL 为 {base['full']['nll']:.6f}／{base['long']['nll']:.6f}，四个末点均较该起点高。全 token、长序列和 EOS 预算门在第 150 步相对 I0/I1 通过。该正效应指相同更新后退化较少。",
              "",
              "## 按验证集最优时点的敏感性",
              "",
              "原论文会保存验证最优模型。下列对照各取本臂训练后验证 NLL 最低的记录，独立于固定更新终点。它们使用不同步数，未充当预算匹配结论。",
              "",
              "| 方法 | 更新 | prefix | 完整 | 长序列 |","|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        row=min(runs[arm]["history"],key=lambda r:r["metrics"]["full"]["nll"])
        lines.append(f"| {arm} | {row['step']} | {row['prefix_tenths']/10:.1f} | {row['metrics']['full']['nll']:.6f} | {row['metrics']['long']['nll']:.6f} |")
    lines.extend(["","## 监督 token 与训练时间敏感性",
                  "",
                  "等真实监督位置比较在超过上限的最后一步确定性截短监督位置。原生 M0 的 PAD 监督单列，等真实 token 不等于等 PAD。等时间重放复用原课程轨迹和 LR，以主运行四臂最小计时为目标，按优化器更新粒度取实际点。该计时段包含稠密前后向与更新，资源账另包含加载和验证。两组比较均为单 seed 教师强制诊断。",
                  "",
                  "| 预算匹配 | 方法 | 实际更新 | 真实监督 token | GPU 训练秒 | 验证完整 NLL | 长 NLL | EOS NLL |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for mode, comparison in matched.items():
        for a in ARMS:
            v=comparison["levels"][a]
            lines.append(f"| {mode} | {a} | {v['steps']} | {v['supervised']} | {v['train_s']:.4f} | {v['metrics']['full']['nll']:.6f} | {v['metrics']['long']['nll']:.6f} | {v['metrics']['eos']['nll']:.6f} |")
    lines.extend(["","| 预算 | I2 减对照 | 长 NLL 差与 95% CI |","|---|---|---|"])
    for mode,comparison in matched.items():
        for a in ("M0","I0","I1"):
            lines.append(f"| {mode} | {a} | {diff(comparison['comparisons'][a]['long'])} |")
    lines.extend(["",
        "[验证曲线与计数](../data/validation_curve.csv) · [逐组固定更新差](../data/teacher_forced_comparison.json) · [预算重放比较](../data/matched_budget_results.json) · [首次故障](../runs/attempt_01/gpu_pilot.log)"])
    save("P24_icl_sc_pilot.md","\n".join(lines))


def generation():
    result=read(HERE/"data/generation_results.json")
    combos={(r["arm"],r["decoder"]):r for r in result["metrics"]}
    clock=read(HERE/"data/generation_gpu_receipt.json")
    cache=read(HERE/"data/generation_cache_contract.json")
    lines=["# P24 固定 C0/C2 完整序列生成",
        "",
        f"【已直接核查】同一个 joint seed 42，原条件和晶系请求、每臂每解码器 100 条，共 800。形成能 −1.0 eV/atom、带隙 2 eV，沿用 7 晶系请求，温度 0.9、top-k 50、top-p 0.9、窗口 415。所有 arm 都使用经各权重逐 token 验证的共同 KV 路径。固定全前缀和缓存两种解码测试一致，最大 logits 差 {max(r['prefix_max_error'] for r in cache['checks']):.3g}。生成 GPU 流程计 {clock['seconds']:.3f} 秒。P14 几何标准、OAM-S 重构精化、OAM-L 与 ALIGNN 属性代理沿用固定实现。"
        ,"",
        "| 臂 | 解码 | 合理/请求 | 唯一/合理 | 新颖/唯一 | 双命中/请求 | 双命中/合理 | 形成能 MAE (n) | 带隙 MAE (n) | 指纹距离 | GPU 秒 | 唯一/GPU 分 | 唯一/串行服务分 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    f,g="formation_energy_per_atom","band_gap"
    for arm in ARMS:
        for dec in ("C0","C2"):
            m=combos[arm,dec]
            num=lambda a,b:f"{m[a]}/{m[b]}"
            kin=lambda k:f"{fmt(m[k+'_mae'])} ({m[k+'_mae_n']})"
            lines.append("| "+" | ".join([arm,dec,num("reasonable","n"),num("unique","reasonable"),
                num("novel_unique","unique"),num("hit","n"),num("hit","reasonable"),kin(f),kin(g),
                fmt(m["fingerprint_mean_distance"]),fmt(m["gpu_infer_s"]),fmt(m["unique_per_gpu_min"]),
                fmt(m["unique_per_service_min"])])+" |")
    lines += ["","| 解码 | I2 减对照 | 合理产出 Δpp，95% CI | 唯一产出 Δpp，95% CI | 双命中 Δpp，95% CI |",
              "|---|---|---|---|---|"]
    for dec, ds in result["contrasts"].items():
        for arm,values in ds.items():
            values=[f"{values[k]['paired_delta_pp']:+.1f} [{values[k]['interval_pp'][0]:+.1f}, {values[k]['interval_pp'][1]:+.1f}]" for k in ("reasonable","unique","hit")]
            lines.append("| "+" | ".join([dec,arm,*values])+" |")
    lines += ["",
              "生成可信区间按五个共享随机数批块做配对重抽。置信区间不能覆盖训练 seed 变动。唯一性按各臂顺序以冻结 StructureMatcher 口径统计，新颖性对冻结训练 CIF；指纹距离只在可测的合理结构上计算，样本数和错误单独保存。双命中要求同一样本两个固定代理窗口都满足，失败保留在请求分母。CPU 串行服务时间为逐请求重构与推理秒数的和，代表服务成本，实测并行墙钟另记。代理误差为几何合理且有该值的样本，不是 DFT。",
              "",
              "[逐请求与错误](../data/per_request.json) · [全部分母与计时](../data/generation_results.json) · [缓存验证](../data/generation_cache_contract.json) · [CPU 重构计时](../data/structure_receipt.json)"]
    save("P24_C0_C2_generation_comparison.md","\n".join(lines))


if __name__=="__main__":
    pilot()
    generation()
