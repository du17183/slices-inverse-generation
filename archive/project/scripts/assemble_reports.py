"""Compile the fixed development studies and preserve any absent or failed rows."""
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import statistics as st

ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/"configs/development.json").read_text())
NAMES={"eform":"形成能＋晶系","bandgap":"带隙＋晶系","joint":"形成能＋带隙＋晶系"}
PROP={"formation_energy_per_atom":"eform","band_gap":"gap"}


def load(p):
    return json.loads(p.read_text()) if p.is_file() else {}


def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines()] if p.is_file() else []


def read(p):
    return p.read_text().strip() if p.is_file() else ""


def iso(s):
    return datetime.fromisoformat(re.sub(r"[.,](\d{6})\d*",r".\1",s))


def num(v,d=3):
    return "—" if v is None else f"{v:.{d}f}"


def gen_job(objective,seed):
    name=f"baseline_{objective}_seed{seed}"
    q=ROOT/"experiments"/name
    e=q/"evaluation"
    p=ROOT/"logs"/name
    m=load(q/"metrics.json")
    g=load(e/"evaluation.json")
    schema=CFG["objectives"][objective]["labels"]
    extras={"parameters":"parameters","precision":"precision","best_epoch":"best_epoch","val_ce":"best_val_ce",
            "train_s":"train_seconds","generation_s":"generate_seconds","samples_per_s":"samples_per_second",
            "peak_alloc_MiB":"peak_allocated_MiB","peak_reserved_MiB":"peak_reserved_MiB"}
    row=dict(objective=objective,seed=seed,physical_gpu=int(m["gpu"]) if m else None,gpu_uuid=m.get("gpu_uuid"),
        status="PASS" if read(p/"pipeline_status.txt")=="PASS" else ("FAIL" if read(p/"status.txt") not in ("","0") else "INCOMPLETE"),
        checkpoint=f"../experiments/{name}/baseline.pt" if (q/"baseline.pt").is_file() else None,
        start_CST=read(p/"start.txt"),end_CST=read(p/"end.txt"),
        scope="SLICES v4.0.2 repository development corpus")
    row.update({k:m.get(key) for k,key in extras.items()})
    row.update({f"test_{k}":m.get("test",{}).get(k) for k in (
        "native_ce","native_accuracy","native_perplexity","content_eos_ce","content_eos_accuracy","content_eos_perplexity")})
    row["epochs"]=len(m.get("train_ce",[])) if m else None
    row["gpu_h"]=(iso(row["end_CST"])-iso(row["start_CST"])).total_seconds()/3600 if row["start_CST"] and row["end_CST"] else None
    for k in ("requests","eos","valid_pad_envelopes","syntax","parse","native_graph","reconstruct","reasonable",
              "confirmed_relax","unique","novel_unique","element_set_Jaccard_distance","decode_wall_s"):
        row[k]=g.get(k)
    row["valid_per_min_sample_and_decode"]=g["reasonable"]*60/(m["generate_seconds"]+g["decode_wall_s"]) if m and g else None
    for key,short in PROP.items():
        summary=load(e/f"proxy_{key}.json")
        row[f"{short}_eligible"]=summary.get("eligible_predictions") if key in schema else None
        row[f"{short}_mae"]=summary.get("mae") if key in schema else None
        row[f"{short}_hits"]=summary.get("hits") if key in schema else None
    hit=0
    n=0
    if objective=="joint" and g:
        data={key:{i["id"]:i for i in rows(e/f"proxy_{key}.jsonl")} for key in schema}
        for i in range(g["requests"]):
            r=[data[k].get(i,{}) for k in schema]
            if not all("absolute_error" in v for v in r):
                continue
            n+=1
            hit+=all(r[j]["absolute_error"]<=CFG["property_bounds"][key] for j,key in enumerate(schema))
    row["joint_eligible"]=n if objective=="joint" and g else None
    row["joint_hits"]=hit if objective=="joint" and g else None
    return row


def table(headers,rows):
    return "\n".join("| "+" | ".join(str(v).replace("|","\\|") for v in x)+" |" for x in [headers,["---"]*len(headers),*rows])


def average(job,key):
    v=[z[key] for z in job if z[key] is not None]
    if not v:
        return "—"
    return num(st.mean(v))+(f" ± {num(st.stdev(v))}" if len(v)>1 else "（1 例）")


def main():
    jobs=[gen_job(o,s) for o in CFG["objectives"] for s in CFG["training"]["seeds"]]
    n=sum(x["status"]=="PASS" for x in jobs)
    with (ROOT/"reports/experiment_summary.csv").open("x") as f:
        w=csv.DictWriter(f,list(jobs[0]))
        w.writeheader(); w.writerows(jobs)
    gpuh=sum(x["gpu_h"] or 0 for x in jobs)
    smoke_records=[]
    for basename in ("smoke_eform_seed42","smoke_eform_seed42_v2"):
        a,b=[read(ROOT/"logs"/basename/f"{x}.txt") for x in ("start","end")]
        if a and b:
            smoke_records.append((iso(b)-iso(a)).total_seconds()/3600)
    platform_counts=dict((g,sum(j["physical_gpu"]==g and j["status"]=="PASS" for j in jobs)) for g in (3,4))
    smoke=load(ROOT/"experiments/smoke_eform_seed42_v2/evaluation/evaluation.json")
    source=dict(
        studies=jobs,development_passed=n,paper_status="BLOCKED",
        gpu_h_formal=gpuh,gpu_h_smoke=sum(smoke_records),formal_by_physical_gpu=platform_counts,
        smoke=smoke,content_accuracy=load(ROOT/"experiments/smoke_eform_seed42_v2/overfit.json")["final"]["content_eos_accuracy"])
    with (ROOT/"reports/result_digest.json").open("x") as f:
        json.dump(source,f,indent=2,ensure_ascii=False)
    graph_summary=load(ROOT/"reports/graph_reject_counts.json")
    reject_digest=", ".join(f"{name} {count}" for name,count in graph_summary.get("native_graph_rejections",{}).items())
    outputs=[
      "# MatterGPT 基线运行报告",
      f"**v4.0.2 开发基线 {n}/9 完成。原论文完整 Alex-20 复现 BLOCKED。** 使用固定原生模型实现、无结构级已识别泄漏的开发划分及固定 CPU 重构后端。所有失败与未重构请求保留在 {CFG['sampling']['count']} 个原始请求的分母内。",
      "## 测试 A–D",
      "A 读取 100 条结构身份已知样本，token、属性、EOS 和 PAD 都校验通过。B 初试 144 步未过 memorization 门，固定样本和判据后增加到 880 步，content+EOS CE 从 5.3891 降至 0.02336，准确率 98.94%。C 保存 100 条贪心之外的原生抽样输出及完整 RNG 种子，100 条出现 EOS，88 条过原生解析。D 固定前 24 选作重构，22 条合理，22 条记录 BFGS 返回收敛。首轮读出少保留一个 token 的失败保留，C/D 使用修正后从原 token 按官方规则读出的数据。",
      "[冒烟验证](../experiments/smoke_eform_seed42_v2/) · [首次梯度预算不足](../experiments/smoke_eform_seed42/overfit.json) · [生成读出修复](readout_incident.md)",
      "## 训练和生成合同",
      "原生双分支各 8 层，hidden 512、8 头、FFN 2048、词表 183、窗口 415。原生 embedding、注意力和残差 dropout 0.1。20 轮上限，batch36，AdamW 峰值 LR 3.3e-4、betas (0.9,0.95)，梯度裁剪 1.0。验证 CE 选取最优权重，严格 CPU load 后再运行独立测试和固定条件抽样。前缀因果测试最大变化 0。原生 PAD CE 保留，并另报只含正文和首个 EOS 的 CE/准确率。每个数值任务固定 100 个请求，七种晶系按原定义轮转。形成能目标 -1.0 eV/atom、带隙 2.0 eV，联合任务同时给两个值。温度 0.9、top-k 50、top-p 0.9。模型和采样算法来自封存源码。",
      "## 逐 seed 结果",
      table(["条件","seed","物理卡","状态","最佳轮","验证 CE","测试原生 CE","正文+EOS CE","正文+EOS Acc","正文+EOS PPL","架构参数","GPU·h"],
            [[NAMES[r["objective"]],r["seed"],r["physical_gpu"],r["status"],r["best_epoch"],num(r["val_ce"],4),
              num(r["test_native_ce"],4),num(r["test_content_eos_ce"],4),num(r["test_content_eos_accuracy"],4),
              num(r["test_content_eos_perplexity"],4),r["parameters"],num(r["gpu_h"],4)] for r in jobs]),
      table(["条件","seed","EOS","语法","解析","图校验","重构","合理","收敛","唯一","新颖","生成/s","合理/min"],
            [[NAMES[r["objective"]],r["seed"],*[r[k] for k in ("eos","syntax","parse","native_graph","reconstruct","reasonable",
                 "confirmed_relax","unique","novel_unique")],num(r["samples_per_s"],2),num(r["valid_per_min_sample_and_decode"],2)] for r in jobs]),
      "合格几何使用有限坐标、体积/原子 2–150 Å³、晶格条件数 ≤30、跨 PBC 的元素共价半径碰撞检查和组成一致。BFGS 返回值另外统计。唯一数在合理结构内作 StructureMatcher 配对；新颖数在唯一结构中对训练 CIF 判定。多样性指标为合理结构前两两元素集 Jaccard 距离。每 seed 以同一固定匹配口径、独立随机种子计算。合理/min 的墙钟分母为抽样加该 seed 的批重构。",
      f"原生图拒绝的 CPU 复测统计 {graph_summary.get('n',0)} 条。{reject_digest}。统计的是冻结检查器的首次拒绝分支，分支拒绝不等于对所有重构算法的数学不可实现证明。 [拒绝分支与原始行](graph_reject_audit.csv)",
      "## 属性代理",
      "带隙采用 JARVIS HTS ALIGNN，形成能采用 OAM-L 能量减去原项目 `chemPotMP.json` 的元素参考再除以原子数。在同一 238 个未参与选优的开发 CIF 上，与原数据标签比较，两套预测各覆盖 238/238，MAE 分别为 0.23235 eV 和 0.18608 eV/atom。训练集与代理势训练样本的重叠未认证，参考能的标度须另行校准。原论文训练和 DFT 评价口径另保持。",
      table(["条件","seed","形成能代理 MAE／n","带隙代理 MAE／n","形成能 hit/100","带隙 hit/100","同时 hit/100"],
            [[NAMES[r["objective"]],r["seed"],f"{num(r['eform_mae'])}／{r['eform_eligible']}" if r["eform_eligible"] is not None else "—",
              f"{num(r['gap_mae'])}／{r['gap_eligible']}" if r["gap_eligible"] is not None else "—",
              r["eform_hits"],r["gap_hits"],r["joint_hits"]] for r in jobs]),
      "MAE 分母为几何合理且有该代理值的样本。Hit 使用独立冻结的 ±0.35 eV/atom、±0.35 eV 开发窗口，分母保留全部 100 请求。联合 hit 要求同一结构满足两窗。所有预测均标注代理。此固定目标结果衡量该目标下的可用产出，条件响应的单调性需要多个目标的配对检查。",
      "## 三 seed 描述性汇总",
      table(["条件","完整 seed","正文+EOS CE","合理数","多样性","形成能 MAE","带隙 MAE","双命中"],
            [[NAMES[o],sum(j["status"]=="PASS" for j in jobs if j["objective"]==o),
              *[average([j for j in jobs if j["objective"]==o],k) for k in (
               "test_content_eos_ce","reasonable","element_set_Jaccard_distance","eform_mae","gap_mae","joint_hits")]] for o in CFG["objectives"]]),
      f"报告均值 ± seed 间样本标准差。计时记录正式 {gpuh:.4f} GPU·h，加两次冒烟 {sum(smoke_records):.4f} GPU·h。物理 GPU3 完成 {platform_counts[3]} 组，GPU4 完成 {platform_counts[4]} 组。CSV 另给每次分母、GPU UUID、显存、运行时间和最佳 checkpoint。",
      "## 论文复现状态",
      "公开 Zenodo 资产的服务器请求返回 403，HF 权重请求遇 TLS EOF。已取得 2024 原始源码，并实测原模型一轮正反向调用。仓库自带的 Alex 资产只有 SLICES 与带隙，缺少原始 CIF 链接、双性质标签、已认证作者划分和可加载权重。当前结果可用于原生 v4 的同划分工程对照。取得原作者归档及对应训练输入后，再用原版兼容的解码器完成原论文阶段。",
      "[逐运行 CSV](experiment_summary.csv) · [基线 checkpoint 和日志](../experiments/) · [训练合同](../configs/development.json) · [评价误差](../data/metadata/) · [数据阻塞](dataset_audit.md)"]
    with (ROOT/"reports/baseline_report.md").open("x") as f:
        f.write("\n\n".join(outputs)+"\n")
    with (ROOT/"README.md").open("x") as f:
        f.write(f"""# SLICES 材料逆向生成基线

**v4.0.2 工程基线 {n}/9 完成。原论文完整复现 BLOCKED。** 项目保存在 dxl，使用 compute-1 物理 3、4 卡，使用隔离开发环境与已校验的公开解码、代理权重。

- 代码锁定了四个原 Git 仓库与一个 v4.0.2 独立快照。MatterGPT 与 MatGPT 使用不同的条件注入和权重接口。
- 源快照恢复 2,383 个 CIF，复核后固定 1,903／238／238 的开发划分。公开带隙文件有 280,033 行，记录缺口见数据报告。
- 训练与评价按三个种子和三个条件任务记录。当前只保留创新接口形状，开关关闭。

| 交付 | 路径 |
| --- | --- |
| 源码审计 | [code_audit.md](reports/code_audit.md) |
| 运行环境 | [environment_report.md](reports/environment_report.md) |
| 数据与防泄漏 | [dataset_audit.md](reports/dataset_audit.md) |
| 实测基线 | [baseline_report.md](reports/baseline_report.md) |
| 实验总表 | [experiment_summary.csv](reports/experiment_summary.csv) |
| 后续计划 | [next_stage_plan.md](reports/next_stage_plan.md) |
| 文件身份 | [SHA256SUMS](SHA256SUMS) |
""")
    print(n,gpuh,platform_counts)


if __name__=="__main__":
    main()
