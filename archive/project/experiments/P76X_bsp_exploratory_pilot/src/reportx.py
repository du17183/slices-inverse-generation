"""P76-X report assembly using only retained measured receipts."""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon

H=Path(__file__).resolve().parents[1]
R=H/"reports"
ARMS=("A1","A2","A3","A4")
MAIN=("A0","A0-T",*ARMS)
CASES=(*MAIN,*(x+"eq" for x in ARMS))
NAMES=dict(A0="Frozen + C2",A1="MLE",A2="K2 Parallel MTP",A3="BSP",A4="BSP-Shuffled")
NAMES["A0-T"]="Frozen + C2, T=1.08"


def read(path):
    return json.loads((H/path).read_text())


def write(file,text):
    (R/file).write_text("\n".join(text)+"\n")


def num(x,f=3):
    return "—" if x is None else f"{float(x):.{f}f}"


def percent(x):
    return "—" if x is None else f"{float(x):.2f}%"


def ci(item):
    a,b=item["centered95"]
    return f"{item['delta_pp']:+.2f} [{a:+.2f}, {b:+.2f}]"


def budget():
    result=[]
    for file in ["gpu_budget.jsonl",*(f"gpu_lease_{k}.jsonl" for k in ("local","remote5","remote6"))]:
        p=H/"logs"/file
        if p.exists():
            rows=[json.loads(x) for x in p.read_text().splitlines()]
            start={x["id"]:x for x in rows if x["event"]=="start"}
            end={x["id"]:x for x in rows if x["event"]=="end"}
            if set(start)!=set(end):
                raise ValueError("GPU lease open at report assembly")
            for k,q in end.items():
                r=start[k]
                result.append(dict(host=q.get("host","compute-1"),gpu=q.get("card",q.get("physical_gpu")),
                     uuid=q["uuid"],wall_s=q["wall_s"],process_status=q["status"],command=" ".join(r.get("cmd",())),
                     gpu_h=q["wall_s"]/3600,accounting=q.get("accounting","process start to exit")))
    assert sum(v["wall_s"] for v in result)<=14400
    with (H/"logs/resource_ledger.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    return result


def training(locked):
    lams=read("training/lambda_dev.json")
    rows={a:read(f"training/{a}/done.json") for a in ARMS}
    metrics={a:read(f"training/{a}/validation_{locked['updates']}.json") for a in ARMS}
    pre={a:read(f"training/{a}/validation_0.json") for a in ARMS}
    results=["# P76-X 训练结果",
          "",
          "| λ | 开发更新 | A_val NLL | A_val 属性 MAE | λ∥属性梯度∥/∥主梯度∥ |",
          "|---:|---:|---:|---:|---:|"]
    for q in lams:
        results.append(f"| {q['weight']} | {len(q['updates'])} | {num(q['validation']['nll'],4)} | {num(q['validation']['property_mae'],4)} | {num(q['gradient']['all']['weighted_ratio'])} |")
    results.extend(["",f"锁定 λ={locked['lambda']}。正式单 Seed 45042。属性 MAE 使用原量纲的 A_val 正常标签。K2 辅助目标为未来 token。",
                    "",
                    "| 臂 | 步数 | 初始验证 NLL | 终点验证 NLL | 初始属性 MAE | 终点属性 MAE | 累计训练 event 秒 | 训练 event GPU·h | 分臂运行秒 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for a,q in rows.items():
        old,new=pre[a],metrics[a]
        event=q['totals']['event_s']
        results.append(f"| {NAMES[a]} | {q['updates']} | {num(old['nll'],4)} | {num(new['nll'],4)} | {num(old['property_mae'],4)} | {num(new['property_mae'],4)} | {event:.2f} | {event/3600:.4f} | {q['held_wall_s']:.2f} |")
    attempted=[json.loads(line)["step"] for line in (H/"training/A2/updates.jsonl").read_text().splitlines()]
    attempts=len(attempted)-len(set(attempted))
    results += ["",f"A2 的分臂运行秒来自恢复段。A1 完成后自有串行进程移交，A2 从落盘模型、AdamW 和 RNG 续跑，保留 {attempts} 条中断前未落盘更新的重复尝试日志。执行租约统计总持卡时间，涵盖重复尝试、加载、验证、存档和失败。","",
      "[逐臂 CUDA 与墙钟](../logs/resource_ledger.csv) · [锁定训练合同](../configs/execution_lock.json)"]
    write("P76X_training_results.md",results)
    return rows,metrics,pre


def generation(data,choices):
    lines=["# 固定请求预算的 C2 生成结果","",
           "主窗口为 −1.00±0.35 eV/atom。全部请求进入分母。联合产出要求合理、唯一、库外并由对应估计器命中。",
           ""]
    for scope in ("primary","all"):
        lines+=["## 主窗口" if scope=="primary" else "## 三目标合计","",
               "| 臂 | 请求 | 合理 | 合理唯一率 | 严格库外合理唯一率 | 扩展库外合理唯一率 | ALIGNN 联合 | P0 联合 | ALIGNN MAE | P0 MAE |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a in MAIN:
            q=data[scope][a]
            m=q["metrics"]
            lines.append(f"| {NAMES[a]} | {q['n']} | {q['reasonable']} | {percent(m['ALIGNN']['supervised']['unique'])} | {percent(m['ALIGNN']['supervised']['novel'])} | {percent(m['ALIGNN']['union']['novel'])} | {percent(m['ALIGNN']['supervised']['joint'])} | {percent(m['P0']['supervised']['joint'])} | {num(m['ALIGNN']['mae'],4)} | {num(m['P0']['mae'],4)} |")
        lines.append("")
    lines+=["## 主窗口配对比较（百分点）","",
             "| BSP−比较组 | ALIGNN 联合差 [95% CI] | P0 联合差 [95% CI] | 严格库外合理唯一差 | 合理唯一差 |",
             "|---|---|---|---|---|"]
    for a in ("A0","A0-T","A1","A2","A4"):
        lines.append(f"| {NAMES[a]} | {ci(choices[f'A3_vs_{a}:ALIGNN:joint'])} | {ci(choices[f'A3_vs_{a}:P0:joint'])} | {ci(choices[f'A3_vs_{a}:ALIGNN:novel'])} | {ci(choices[f'A3_vs_{a}:ALIGNN:unique'])} |")
    lines+=["","## 覆盖、几何与成本","",
             "| 臂 | ALIGNN/P0 覆盖（合理端点分母） | ALIGNN / P0 窗内命中（全部 500） | 几何均距 | GPU 解码秒 | CPU 重构服务秒 |",
             "|---|---|---|---:|---:|---:|"]
    for a in MAIN:
        q=data["all"][a]
        m=q["metrics"]
        g=read(f"statistics/geometry_{a}.json")
        gen=read(f"generation/{a}/done.json")
        seconds=sum(t["held_segment_s"] for t in gen["timings"])
        lines.append(f"| {NAMES[a]} | {m['ALIGNN']['coverage_count']}/{m['P0']['coverage_count']}（{q['reasonable']}） | {percent(m['ALIGNN']['supervised']['hits'])}/{percent(m['P0']['supervised']['hits'])} | {num(g['rdf_composite_mean'],4)} | {seconds:.2f} | {q['cpu_s']:.2f} |")
    cpu=read("reconstruction/formal_receipt.json")
    predictor=read("evaluators/ALIGNN_receipt.json")
    original=H/"logs/reconstruction_before_resume.json"
    prior=read(original.relative_to(H)) if original.exists() else None
    cpu_runtime=f"完结段墙钟 {cpu['wall_s']:.2f} 秒"
    if prior:
        cpu_runtime+=f"，中断前最后一张收据为 {prior['n']} 请求和 {prior['wall_s']:.2f} 秒"
    lines+=["","几何均距为冻结 P30 复合距离，只在可计算结构上描述。CPU 服务时间对所有请求求和。全部失败保留在分母。",
       f"重构流水线处理 {cpu['n']}/{cpu['total']} 请求，最多 {cpu['n_workers']} 个工作进程。{cpu_runtime}。ALIGNN 核对并补齐 {predictor['count']} 个端点记录，完结段墙钟 {predictor['elapsed_s']:.2f} 秒。这些墙钟包含等待上游。已落盘端点在恢复时只校验和读取。",
       "", "## 属性窗口边界敏感性", "",
       "P76-R 的 WBM D1 上，ALIGNN 的 MAE 为 0.0909 eV/atom，目标窗精确率 79.78%，召回率 83.53%。P0 分别为 0.07030 eV/atom、86.21% 和 88.24%。这些是已知标签结构的评价器诊断。[P76-R 原始报告](../../P76R_bsp_evaluation_and_training/reports/P76R_evaluator_validation.md)",
       "",
       "| 臂 | ALIGNN 原窗 | ALIGNN 内缩 0.05 | P0 原窗 | P0 内缩 0.05 |",
       "|---|---:|---:|---:|---:|---:|"]
    for a in MAIN:
        primary=data["primary"][a]["metrics"]
        vals=[v for k in ("ALIGNN","P0") for v in (primary[k]["supervised"]["joint"],primary[k]["inside_by_0p05_joint_pp"])]
        lines.append(f"| {NAMES[a]} | "+" | ".join(map(percent,vals))+" |")
    lines+=["","内缩只用于检视结果对代理边界的敏感性。D1 的误差尺度未被当作生成集的误差模型。","",
       "[三目标指标、覆盖、构成与边界敏感性](../statistics/metrics.json) · [重抽原始数组](../statistics/comparisons_and_draws.json) · [逐请求与异常](../statistics/)"]
    write("P76X_generation_results.md",lines)


def equal_budget(data,choices,train,locked):
    samples=data["primary"]; lines=["# 等 GPU 训练计算对照","",
        f"锁定累计 CUDA event 时钟 {locked['equal_event_s']:.2f} 秒。步数允许不同。运行墙钟、共享负载和所有区间见资源表。","",
        "| 臂 | 步数 | CUDA event s | 比锁钟偏差 | 正向有效 token | 合理唯一率 | ALIGNN 代理联合 | P0 代理联合 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,v in train.items():
        t=v["equal_budget"]
        q=samples[a+"eq"]["metrics"]
        lines.append(f"| {NAMES[a]} | {t['step']} | {t['event_s']:.3f} | {100*(t['event_s']/locked['equal_event_s']-1):+.2f}% | {t['tokens']} | {percent(q['ALIGNN']['supervised']['unique'])} | {percent(q['ALIGNN']['supervised']['joint'])} | {percent(q['P0']['supervised']['joint'])} |")
    lines+=["","| BSP−比较组 | ALIGNN 联合差 [95% CI] | P0 联合差 [95% CI] |","|---|---|---|"]
    for a in ("A0","A0-T","A1eq","A2eq","A4eq"):
        lines.append(f"| {NAMES[a[:2]] if a.endswith('eq') else NAMES[a]} | {ci(choices[f'A3eq_vs_{a}:ALIGNN:joint'])} | {ci(choices[f'A3eq_vs_{a}:P0:joint'])} |")
    lines+=["","同样的独立请求组。这里的等时比较不包含推理与重构费，它们单独记录在预算账本。已知共享争用不同，CUDA event 时间只能作为服务时钟，不表征同一硬件独占时单位运算成本。"]
    write("P76X_equal_compute_comparison.md",lines)


def mechanism(data,windows):
    response=read("statistics/responses.json")
    encoding=read("mechanism/independent_encoding.json")
    n_ok=sum(q["status"]=="OK" for q in encoding)
    encoded={}
    gradients={}
    layers={}
    for a in ("A3","A4"):
        files=sorted((H/f"training/{a}").glob("gradient_*.json"))
        d={int(p.stem.split("_")[1]):json.loads(p.read_text()) for p in files}
        cos=[v["all"]["cosine"] for v in d.values()]
        gradients[a]=(sum(v<0 for v in cos),len(cos),cos)
        avg={}
        block_keys={k for v in d.values() for k in v if k.startswith("blocks_")}
        for k in block_keys:
            avg[k]=float(np.mean([v[k]["property_norm"] for v in d.values() if k in v]))
        layers[a]=sorted(avg.items(),key=lambda q:-q[1])[:4]
    lines=["# 条件利用、表征及梯度交互","",
           f"独立 WBM CSE 可用 SLICES 编码 {n_ok}/{len(encoding)}。用于固定权重机制探针。D1 曾用于评价器验证。",
           "",
           "| 臂 | 正确条件 NLL | 错−正确 | 假标签−正确 | 无属性−正确 | 同组成换标签−正确 | ALIGNN 响应斜率 | P0 响应斜率 | Ridge 斜率 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("A0",*ARMS):
        path=H/f"mechanism/condition_{a}.json"
        c=read(path.relative_to(H))["summary"] if path.exists() else {}
        encoded[a]=c
        row=[NAMES[a],*[num(c.get(k),5) for k in ("correct_nll","wrong_minus_correct","random_minus_correct","no_property_minus_correct","same_composition_minus_correct")]]
        row.extend(num(response[a][k]["slope"],4) for k in ("ALIGNN","P0","ridge"))
        lines.append("| "+" | ".join(row)+" |")
    lines+=["","| 臂 | 冻结线性探针（eV/atom） | 同组成排序 | 组成 L1 | 节点数 MAE |","|---|---:|---:|---:|---:|"]
    for a in ("A0",*ARMS):
        path=H/f"mechanism/linear_{a}.json"
        c=read(path.relative_to(H))["summary"] if path.exists() else {}
        lines.append(f"| {NAMES[a]} | {num(c.get('energy_mae'),4)} | {num(c.get('same_composition_ranking'),4)} | {num(c.get('composition_l1'),4)} | {num(c.get('node_mae'),4)} |")
    lines+=["","## 组成与残差","",
      "| 臂 | 条件响应 ALIGNN−Ridge 斜率（同有效面板） | 低/高目标共有约分式数 | 约分式 JS vs MLE |","|---|---:|---:|---:|"]
    rows_a1=read("statistics/rows_A1.json")
    d1=data["all"]["A1"]["formula_counts"]
    common={}
    for a in MAIN:
        rows=read(f"statistics/rows_{a}.json")
        good=[r for r in rows if r["reasonable"] and r["ALIGNN"] is not None and r["ridge"] is not None]
        x=np.array([r["target"] for r in good])
        y=np.array([r["ALIGNN"]-r["ridge"] for r in good])
        coef=float(np.polyfit(x,y,1)[0]) if np.ptp(x)>0 else None
        lo={r["formula"] for r in good if r["target"]==-1.35}
        hi={r["formula"] for r in good if r["target"]==-.65}
        overlap=lo&hi
        common[a]=len(overlap)
        cur=data["all"][a]["formula_counts"]
        space=sorted(set(cur)|set(d1))
        js=float(jensenshannon([cur.get(f,0) for f in space],[d1.get(f,0) for f in space])**2)
        lines.append(f"| {NAMES[a]} | {num(coef,4)} | {len(overlap)} | {js:.4f} |")
    lines+=["","自由生成中固定组成的两端可比较覆盖量见上表。同组成 WBM 条件交换保留几何与 SLICES 输入。后者是 teacher-forcing 诊断。未运行附加的强制组成前缀生成对照。","",
        "## 训练梯度探针","",
        "| 臂 | 固定 Probe 批冲突次数 | 全局余弦从低步到高步 | 属性梯度平均范数最大的 Transformer 块 |",
        "|---|---:|---|---|"]
    for a,(neg,n,cs) in gradients.items():
        keys="，".join(f"{k} ({v:.3g})" for k,v in layers[a])
        lines.append(f"| {NAMES[a]} | {neg}/{n} | {', '.join(f'{v:+.3f}' for v in cs)} | {keys} |")
    lines+=["","梯度冲突是固定 Batch 在所测步的余弦符号。块排序采用反向监督梯度范数。参数更新按臂的 `done.json` 保存。不能从范数或表示改善单独推断生成联合产出。"]
    write("P76X_mechanism_analysis.md",lines)
    return encoded,gradients,layers,common


def finish():
    lock=read("configs/execution_lock.json")
    report=read("statistics/metrics.json")["endpoints"]
    compare=read("statistics/comparisons_and_draws.json")
    led=budget()
    tr,tm,pr=training(lock)
    generation(report,compare["same_exposure"])
    equal_budget(report,compare["equal_compute"],tr,lock)
    ct,conflicts,layers,co=mechanism(report,compare)
    original=compare["same_exposure"]
    eq=compare["equal_compute"]
    bsp=original["A3_vs_A1:ALIGNN:joint"]
    aux=original["A3_vs_A1:P0:joint"]
    same=original["A3_vs_A4:ALIGNN:joint"]
    e=eq["A3eq_vs_A1eq:ALIGNN:joint"]
    ep=eq["A3eq_vs_A1eq:P0:joint"]
    main=report["primary"]
    guard_unique=original["A3_vs_A1:ALIGNN:unique"]["delta_pp"]
    guard_novel=original["A3_vs_A1:ALIGNN:novel"]["delta_pp"]
    strongest=min(original[f"A3_vs_{a}:ALIGNN:joint"]["delta_pp"] for a in ("A0","A0-T","A2"))
    matched=all(abs(t["equal_budget"]["event_s"]/lock["equal_event_s"]-1)<=.05 for t in tr.values())
    cond=ct["A3"].get("wrong_minus_correct")
    cond0=ct["A1"].get("wrong_minus_correct")
    if not matched:
        uncertainty="训练 CUDA 时钟未达到匹配容差。"
    elif bsp["delta_pp"]*aux["delta_pp"]<0:
        uncertainty="等训练曝光量下，两种代理对 BSP 相对 MLE 的点估计方向相反。"
    elif e["delta_pp"]*ep["delta_pp"]<0:
        uncertainty="等算力下，两种代理对 BSP 相对 MLE 的点估计方向相反。"
    else:
        uncertainty=None
    if uncertainty:
        result="INCONCLUSIVE"
    elif (bsp["delta_pp"]>=3 and bsp["centered95"][0]>0 and e["delta_pp"]>0 and strongest>=-2
          and same["delta_pp"]>0 and guard_unique>=-2 and guard_novel>=-2 and cond is not None and cond0 is not None and cond>cond0):
        result="GO"
    elif (bsp["delta_pp"]<=0 and e["delta_pp"]<=0) or (strongest<-2 and same["delta_pp"]<=0) or min(guard_unique,guard_novel)<-2:
        result="STOP"
    else:
        result="CONDITIONAL GO"
    summary=dict(status=result,uncertainty_reason=uncertainty,gpu_hours=sum(x["gpu_h"] for x in led),same_exposure_ALIGNN=bsp,
         same_exposure_P0=aux,equal_ALIGNN=e,equal_P0=ep,shuffled=same,competition_worst_delta_pp=strongest,
         reasonable_unique_change_pp=guard_unique,strict_novel_unique_change_pp=guard_novel,
         empirical_equal_compute_matched=matched)
    (H/"statistics/decision.json").write_text(json.dumps({k:({u:v for u,v in q.items() if u!="bootstrap_delta"} if isinstance(q,dict) else q)
                                                          for k,q in summary.items()},indent=2)+"\n")
    top=layers["A3"][0][0] if layers["A3"] else None
    lines=["# P76-X 最终裁决","",f"**{result}。** 完成 4 个单 Seed 训练臂、6 个正式生成臂和 4 个等算力臂。总计 {summary['gpu_hours']:.4f} GPU·h。",
      "",
      uncertainty or "裁决依据为锁定的联合产出、强基线、风险护栏与机制验证。",
      "",
      f"主窗口请求级配对比较，BSP−MLE 的 ALIGNN 联合产出 {ci(bsp)} pp，P0 {ci(aux)} pp。等时下分别为 {ci(e)} pp 和 {ci(ep)} pp。",
      "",
      "| 协议问题 | 实测与范围 |","|---|---|",
      "| 1. 正式训练 | 四臂均完成 2,000 更新。 |",
      f"| 2. 属性预测 | BSP 的 A_val 反向误差 {num(pr['A3']['property_mae'])}→{num(tm['A3']['property_mae'])} eV/atom。独立冻结线性探针见机制表。 |",
      f"| 3. 转化为生成收益 | 相对 MLE 的联合产出 {ci(bsp)} pp，等时 {ci(e)} pp。 |"]
    labels=[(4,"MLE","A1"),(5,"K2","A2"),(6,"强冻结 T1.08","A0-T"),(7,"Shuffled","A4")]
    for i,name,arm in labels:
        delta=original[f"A3_vs_{arm}:ALIGNN:joint"]
        lines.append(f"| {i}. 优于{name} | 主窗口 ALIGNN 联合差 {ci(delta)} pp。 |")
    lines.extend([
      f"| 8. 等计算 | 匹配容差达到 {matched}。收益相对 MLE {ci(e)} pp。 |",
      f"| 9. 条件利用 | 换成错误条件相对正确条件 NLL 的差值，BSP {num(cond,5)}，MLE {num(cond0,5)}。 |",
      f"| 10. 组成解释 | BSP 的低/高目标之间共有约分式 {co['A3']} 个。组成、残差和受控交换指标见机制表。 |",
      f"| 11. 预训练生成能力 | BSP 正确条件验证 NLL {num(pr['A3']['nll'])}→{num(tm['A3']['nll'])}。对 MLE 合理唯一差 {guard_unique:+.2f} pp，严格库外合理唯一差 {guard_novel:+.2f} pp。 |",
      f"| 12. 梯度冲突 | 固定步探针出现 {conflicts['A3'][0]}/{conflicts['A3'][1]} 个负余弦。 |",
      f"| 13. 层级影响 | BSP 反向梯度平均范数最大的块 {top}，见完整层表。 |",
      "| 14–15. 下一方向 | 见[下一算法建议](P76X_next_algorithm_recommendation.md)。 |",
      f"| 16–17. 第二算法和独立多 Seed | {('可申请独立复核，仍是候选' if result=='GO' else '当前不启动，保留为探索结果')}。 |",
      "| 18. 真实验证 | 新的全请求预注册抽样、相同协议的独立 DFT 形成能、盲结构配对和三独立训练 Seed。 |",
      "",
      "区间来自单训练 Seed 的成组重抽，不包含跨训练 Seed 的不确定性。两个性质值均为代理。",
      "",
      "[逐请求配对与 CIF 审计](../logs/result_integrity.log) · [持卡与中断保守记账](../logs/resource_ledger.csv)"])
    write("P76X_final_decision.md",lines)
    with (R/"P76X_experiment_summary.csv").open("w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(("panel","case","n","reasonable","unique_pp","strict_novel_pp","extended_novel_pp","ALIGNN_joint_pp","P0_joint_pp","ALIGNN_MAE","P0_MAE"))
        for scope,arms in report.items():
            for a,d in arms.items():
                v=d["metrics"]
                z=v["ALIGNN"]["supervised"]
                wr.writerow((scope,a,d["n"],d["reasonable"],z["unique"],z["novel"],v["ALIGNN"]["union"]["novel"],z["joint"],v["P0"]["supervised"]["joint"],v["ALIGNN"]["mae"],v["P0"]["mae"]))
    print({k:v for k,v in summary.items() if not isinstance(v,dict)},flush=True)


if __name__=="__main__":
    finish()
