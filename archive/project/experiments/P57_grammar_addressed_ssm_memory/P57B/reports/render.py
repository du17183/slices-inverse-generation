"""Build P57-B deliverables from preserved run and analysis receipts."""
from pathlib import Path
import csv
import json
import re

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
OUT=HERE/"reports"
DATA=HERE/"data"
ARMS=("A0","A1","A2","A3","A4","W3")
BINS=("0–32","33–64","65–128","129–256",">256")


def read(path, fallback=None):
    file=HERE/path
    return json.loads(file.read_text()) if file.is_file() else fallback


def table(headers, rows):
    return "| "+" | ".join(map(str,headers))+" |\n| "+" | ".join(["---"]*len(headers))+" |\n"+"\n".join(
        "| "+" | ".join(map(str,row))+" |" for row in rows)


def write(key, value):
    (OUT/f"P57B_{key}.md").write_text(value.strip()+"\n")


def n(x,digits=3):
    return "未测" if x is None else f"{x:.{digits}f}"


def pp(x):
    return "未测" if x is None else f"{100*x:+.2f}"


def ci(value,use_pp=False):
    if value is None or value.get("ci") is None:
        return "未测"
    fn=pp if use_pp else lambda x: n(x,6 if abs(x)<.001 else 4)
    return f'{fn(value["delta"])} [{fn(value["ci"][0])}, {fn(value["ci"][1])}]'


def link(name,path):
    return f"[{name}](../{path})" if (HERE/path).is_file() else "未取得记录"


freeze=read("manifests/frozen.json",{})
qa=read("data/cpu_qa.json",{})
smoke=read("data/smoke.json",{})
gpu=read("logs/gpu_invocation.json")
cpu=read("data/cpu_recon_receipt.json",{})
timing_inv=read("logs/timing_invocation.json")
trained_timing=read("data/trained_timing.json",{})
meas=read("data/analysis.json",dict(endpoint=dict(arms={},pairs={}),generation=dict(arms={},pairs={}),decision=dict(status="INCOMPLETE",checks={})))
endpoint=meas["endpoint"]
gen=meas["generation"]
decision=meas["decision"]
ret=read("data/retrieval_diagnostics.json",{})
regs=read("data/representation_counts.json",{})
train={a:read(f"runs/{a}/receipt.json") for a in ("A1","A2","A3")}
log=HERE/"logs/gpu_pilot_001.log"
reason=next((line for line in reversed(log.read_text().splitlines()) if re.match(r"^[\w.]+(?:Error|Exception):",line)),None) if log.exists() else None
notice="工程或后端门未取得完整数据。" if decision["status"]=="INCOMPLETE" else ("放行 P58 申请。" if decision["status"]=="GO" else "预注册联合门未通过，关闭 P58。")
if gpu is not None and gpu["exit_code"]:
    notice=f'H20 遇到停止项。{reason or "见 GPU 日志和退出码。"}'
total_sec=(gpu or {}).get("seconds",0)+(timing_inv or {}).get("seconds",0)
spend=f'compute-2 物理 GPU {gpu["physical"]} 共 {total_sec:.2f} 秒，{total_sec/3600:.6f} GPU·h。' if gpu else "未取得结束持卡回执。"
history_links=" [P57-A 资源与时延](../../reports/P57A_decision.md) · [P46 历史判定](../../../P46_mtp_k2_replication/reports/P46_decision.md)。"

hashes=freeze.get("init_hashes",{})
write("initialization_audit",f"""
# 协议及初始化

{table(("臂","原骨干张量 SHA256","K2 Block 张量 SHA256","SSM 与记忆张量 SHA256"),
       ((a,*[f'`{v[x]}`' for x in ("base","K2","SSM_memory")]) for a,v in hashes.items()))}

P57-A 的固定零标量初始化复用，历史封存权重不着磁盘写入。同一 Seed42 的骨干和额外 K2 Block 完全相同，A2/A3 部件参数及初始值完全相同。A1 不分配节点表、不访问检索。A4 是同一个 A3 检查点。W3 和 A0 的历史 SHA 已锁，两个强对照都用本轮新请求。早期 CPU 准备发现训练最长样本的 EOS 处于标签槽 415，模型输入窗保持 415，随后以原 P46 的 EOS 标签口径修复。CPU 合同中冻权零门逐位一致、梯度及未来扰动已核查。

{link("初始化/输入清单","manifests/frozen.json")} · {link("CPU 工程回执","data/cpu_qa.json")}
""")
write("training_budget",f"""
# 训练与时间配平预算

硬上限 0.75 GPU·h，单卡共享，同一设备顺序运行避免吞吐混杂。冒烟先看 6 更新/臂，估计正式训练及余下诊断。训练正式线为 2000 更新、每臂 9,266,069 输入 Token 与 9,202,069 K2 标签。活跃计时复用同步阶段边界，目标取 P46 MLE Seed42 的 118.798 秒，误差≤5%。主结果统一更新末 checkpoint。

{table(("臂","冒烟稳态秒/步","冒烟峰值 GiB","匹配步/有效秒/误差"),
  ((a,n(s["mean_step_s"],5),n(s["peak"]/2**30),str((train.get(a) or {}).get("active_match","未达到")))
   for a,s in smoke.get("eyes",{}).items()))}

近似等活跃时长的验证快照，指标定义与主表一致。

{table(("臂","快照步","有效秒","长V Top1（%）","长V NLL","完整边（%）"),
  ((a,r["active_match"]["step"],n(r["active_match"]["active_s"],4),
    pp(r["milestones"][str(r["active_match"]["step"])]["long_v_accuracy"]),
    n(r["milestones"][str(r["active_match"]["step"])]["long_v_nll"]),
    pp(r["milestones"][str(r["active_match"]["step"])]["complete_edge"]))
    for a,r in train.items() if r and r.get("active_match")))}

冒烟总占卡预估 {n(smoke.get("projected_gpu_seconds"),2)} 秒，预估中留1150秒给生成及加载、保存等。{spend} CPU CIF 与匹配单独记录。
""")
write("training_configuration",f"""
# K2 与固定数据

P46 代码复用标准 AdamW（lr 1e−4，β 0.9/0.95，张量矩阵 decay .1，梯度范数裁剪1.0），BF16 autocast 与 FP32 SSD 状态。有效 batch32，无额外累积。标准损失实码为 (CE_next＋CE_future)/2，两项按各自有效标签归一化。目标提取保持 P46 的 K=2 PAD/EOS 行为和官方词表 Head。A2 不用真实 V 计算内容分数。每个正式臂从相同状态重启，训练种子42，固定同一新请求集和晶系组（不同于训练 Seed 的统计单位）。

{table(("拆分或属性","记录"),(("A_train",freeze.get("splits",{}).get("A_train",{}).get("rows","—")),
 ("A_val",freeze.get("splits",{}).get("A_val",{}).get("rows","—")),("固定条件组",freeze.get("request_groups","—")),
 ("固定 Sampling Batch",freeze.get("request_batches","—")),("请求量",500),("目标", "−1.0 eV/atom")))}

[锁定配置](../config/locked.json) · [请求](../data/requests.json) · [P46 目标源码](../../../P45_advanced_sequence_architecture/src/mtp45.py)
""")
val=[]
for a in ("A1","A2","A3"):
    for p in sorted((HERE/"runs"/a).glob("step_*/endpoint_rows.json"),key=lambda p:int(p.parent.name.split("_")[-1])):
        r=json.loads(p.read_text())
        vv=[j["bins"][k] for j in r for k in ("V:3","V:4") if k in j["bins"]]
        q=sum(v[0] for v in vv)
        val.append((a,p.parent.name.split("_")[-1],n(sum(x["nll_sum"] for x in r)/sum(x["n"] for x in r)),
          n(sum(v[3] for v in vv)/q),n(sum(v[1] for v in vv)/q*100,2),
          n(sum(j["edge_hit"] for j in r)/sum(j["edge_n"] for j in r)*100,2)))
write("training_results",f"""
# 训练验收和完整验证轨迹

{notice}

{table(("臂","保存步","全 Token NLL","长 V NLL","长 V Top-1 %","完整边 Exact %"), val)}

检查点的 model/optimizer SHA、保存读回及同曝光计数位于每步目录。CPU 上已做逐位零门、因果和反向测试，SSD 梯度与简单递推的最大差为 {qa.get("results",{}).get("SSD_gradient_abs","—")}。正式训练的 NaN、重退化或资源 STOP 都保留已生成回执与日志。

{link("GPU 原日志","logs/gpu_pilot_001.log")} · {link("冒烟","data/smoke.json")}
""")

long_rows=[]
for a in ("A2","A1","A4","A0","W3"):
    z=endpoint["pairs"].get(a)
    if not z:continue
    long_rows.append((a,ci(z["V_from129_top1"],True),ci(z["V_from129_nll_advantage"]),
                      ci(z["V_from257_top1"],True),ci(z["V_all_top1"],True),ci(z["edge"],True)))
ret_rows=[]
for a,r in ret.items():
    for scope in ("all","V_long"):
        x=r[scope]
        ret_rows.append((a,scope,x["n"],x["correct"],x["invalid"],n(x["average_mass"])))
write("long_range_reference_results",f"""
# 长距离真实 V 与节点检索

Top-1 列为 A3−对照百分点。NLL 优势为对照−A3，正值有利。95% CI 按配对晶体组重抽，Seed42 仅一份。参考跨度用声明位置到真实 U/V 标签位置的 Token 差。长 V 指129以上，超长指257以上。

{table(("对照","长 V Top-1 pp","长 V NLL 优势","超长 V pp","全部 V pp","完整边 pp"),long_rows)}

节点读诊断为独立的同 Checkpoint CPU FP32 观察。A2 比较内容寻址最大权槽是否对应已消费 U，另量在该槽上的 softmax 质量。A3 的地址对齐属于合同，不能当成正确预测 V。目标 V 不进入 Adapter。

{table(("臂","范围","V 次数","对齐已消费 U","无效","在 U 上平均质量"),ret_rows)}

{link("统计体系","data/analysis.json")} · {link("逐 V 检索","data/retrieval_diagnostics.json")}
""")
v=[]
edge=[]
for a,p in endpoint["arms"].items():
    for role in ("U","V"):
        for i,k in enumerate(BINS):
            z=p[f"{role}:{i}"]
            v.append((a,role,k,z["n"],pp(z["accuracy"]),pp(z["top5"]),n(z["nll"]),n(z["mrr"])))
    edge.append((a,pp(p["U:all"]["accuracy"]),pp(p["V:all"]["accuracy"]),pp(p["PERIOD"]["accuracy"]),
                 pp(p["edge_exact"]),pp(p["consecutive"]),p["retrieval_correct_available"],p["retrieval_total"]))
write("endpoint_prediction_results",f"""
# 各端点独立分桶

{table(("臂","端点","跨度","标签数","Top-1 %","Top-5 %","NLL","MRR"),v)}

教师强制，原词表 softmax 前 logits。Top-5 用原 topk。MRR 按有严格更高 logit 的类数。多看 U 与 V 指标无法替代预注册主门。
""")
write("structural_event_results",f"""
# 完整边与相邻边

{table(("臂","U %","V %","周期标签 %","全边三个均命中 %","连续两边均命中 %","可用读","尝试读"),edge)}

边和相邻边均在真实历史前缀的教师强制下按全部组成 Token 命中计算，无结构 rollout。该结果与 C0/C2 推理端点分开。
""")
gr=[]
nr=[]
pr=[]
for cell,a in gen["arms"].items():
    gr.append((cell,a["n"],a["syntax"],a["parser"],a["reconstructed"],a["reasonable"],a["unique"],a["novel"]))
    r=regs.get(cell,{})
    nr.append((cell,a["unique_strings"],r.get("normalized_strings","未测"),
               r.get("distinct_cif_bytes","未测"),a["unique"],a["novel"],a["matched_train"],n(a["geometry"]),a["geo_support"]))
    x=a["property"]
    pr.append((cell,x["available"],x["reasonable"],x["total"],n(x["mae"]),pp(x["coverage"]),pp(x["hit_all"]),pp(x["hit_covered"])))
paired=[]
props=[]
for cell,p in gen["pairs"].items():
    paired.append((cell,ci(p["unique"],True),ci(p["novel"],True),n(p["geometry_ratio"]),n(p["throughput_ratio"])))
    props.append((cell,p["coverage_common"],ci(p["proxy_mae_common"]),ci(p["proxy_coverage"],True)))
write("generation_results",f"""
# 全分母双解码结果

{table(("臂/解码","请求分母","语法","可解析","完整 CIF","合理","合理唯一","训练集外合理唯一"),gr)}

固定 −1.0 eV/atom，P30 原样 C2，P28 首 EOS。每臂每解码同500条请求。失败保留。研究统计利用双向 StructureMatcher，几何合格且未匹配留出 test 的结构构成历史 P46 的 eligible 分母内事件。

{table(("解码与对照","A3−对照合理唯一 pp","训练外合理唯一 pp","几何比","合理唯一/分钟比"),paired)}

{link("生成统计","data/analysis.json")} · {link("CPU 后端","data/cpu_recon_receipt.json")}
""")
write("diversity_novelty_analysis",f"""
# 结构级多样性和新颖性

{table(("臂/解码","不同原始串","不同规范串","不同 CIF 内容","匹配后唯一","训练外唯一","匹配训练的请求","几何组合距离","几何支持"),nr)}

规范串/文件内容为诊断，不参加新颖性。固定 StructureMatcher 双向验证，训练参考 P26，几何 P38/P46 的 RDF、元素、体积、角度。几何均值采用结构级有效配对。失败率和分母见主表。原始规范化异常单列，不将未处理条目解释成唯一。

{link("表示层计数","data/representation_counts.json")} · {link("全量结果","data/analysis.json")}
""")
write("property_control_analysis",f"""
# 形成能代理

用固定 CPU SLI2Cry 后端的 nequip-s+l 能量减冻结元素参考。目标 −1.0 eV/atom，命中阈值沿 P46 的0.35 eV/atom。只评价冻结代理口径。本表的“合理”含全部几何合理构型；共同覆盖按 Request ID 配对。各晶系及组成的分母和值见 JSON。

{table(("臂/解码","有代理","合理","全部","全覆盖 MAE","覆盖%","全请求命中%","覆盖内命中%"),pr)}

{table(("解码与对照","共同覆盖","A3−对照 MAE [95%CI]","覆盖百分点"),props)}

{link("代理逐组统计","data/analysis.json")}
""")
cost=[]
for a,v in train.items():
    if not v:
        continue
    q=v["counts"]
    cost.append((a,n(v["wall_s"]),n(q["step_s"]),n(q["forward_s"]),n(q["backward_s"]),n(q["optimizer_s"]),
                 n(v["peak_allocated"]/2**30),v["final_parameter_count"],n(q["input_tokens"]/q["step_s"],1),
                 n((q["estimated_train_flops"]+q["estimated_adapter_train_flops"])/1e15,3)))
write("training_efficiency",f"""
# 训练效率

{table(("臂","训练墙钟s","有效训练s","前向s","反向s","优化s","峰值GiB","参数","输入Token/s","训练PFLOP估计"),cost)}

FLOPs 由冻结骨干估计加适配器和相似度近似，实测耗时另列。FP32 累计和实际 kernel 选择可使两者比例不同。活跃时间对照详见预算报告。{spend}
""")
infra=[]
for cell,a in gen["arms"].items():
    infra.append((cell,n(a["gpu_s"],2),n(a["recon_s"],2),n(a["matcher_s"],2),n(a["tokens_s"],1),
                  n(a["reconstructed"]/a["recon_s"],3),n(a["reasonable_unique_per_min"],2)))
sub=[]
for a,p in trained_timing.items():
    for mode,data in p.items():
        sub.append((a,mode,*(n(m,4) for m in data["p50_p95_p99_ms"]),
                    n(data["peak_allocated_bytes"]/2**20),len(data["wall_ms"])))
write("inference_efficiency",f"""
# GPU 采样、CPU 重构和匹配时钟

{table(("臂/解码","GPU生成秒","CPU重构秒","Matcher秒","实际计预算Token/s","CIF/CPU秒","合理唯一/分钟"),infra)}

固定 128 Token、训练后权重、不新增采样的操作测量如下。

{table(("臂","操作","P50 ms","P95 ms","P99 ms","峰值allocated MiB","稳态次数"),sub)}
{link("逐次 timing","data/trained_timing.json")}

完整吞吐为已测分项服务时间之和，失败包含在请求分母，CPU 后端固定24 worker。若要并行在线吞吐需专门实测。P57-A 隔离了 prefill、单步、写/读、融合、snapshot、restore、rollback，包含404 Token真实寻址。本轮批量端到端测量不可直接用 CPU 重构耗时推断模型机制优劣。 [P57-A 细项](../../reports/P57A_latency_analysis.md)
""")
write("memory_scaling",f"""
# 内存

P57-A 原 FP32 槽128×4 B＝512 B。完整固定20槽10 KiB，SSM 4×32×16×4 B＝8 KiB，每请求合计18 KiB，另有20个 bool 有效位和 CPU 解析状态。A1 只有8 KiB SSM，A2/A3/A4 保留容量相同的节点表。训练峰值单列。内容检索在每个触发位置另形成20项 FP32 分数。

{table(("批大小","A1额外状态 KiB","A2/A3/A4额外状态 KiB（有效位另计）"),
    ((b,8*b,18*b) for b in (1,8,16,20,32)))}

不同节点数的受控读、写和快照以 P57-A 的实测为准。P57-B 批大小20的实测整流程和固定128 Token的组件测量分开报告。

[训练峰值](P57B_training_efficiency.md) · [P57-A 实测和缩放](../../reports/P57A_memory_scaling.md)
""")
write("novelty_audit",f"""
# 新颖性边界

- 外部可微记忆和内容寻址已有成熟先例。普通内容寻址是 A2 的主要对照，GA-SRM 的可检验差别是将已经消费的合法 U 作为离散槽地址。 [Neural Turing Machines](https://arxiv.org/abs/1410.5401)
- Memory Transformer 和后续 recurrent memory 可用额外记忆 Token、全局信息瓶颈或段间状态。此实现沿原词表 logits，只写已声明节点并在 V 前读一个确定槽。 [Memory Transformer](https://arxiv.org/abs/2006.11527) · [Recurrent Memory Transformer](https://arxiv.org/abs/2207.06881)
- 语法约束生成与持续解析已有 PICARD 等先例。C2 继续负责合法集合。GA-SRM 使用解析事件为残差提供地址。状态空间只是一个公共序列模块，P57-A 依据公开 SSD 数学构造核。 [PICARD](https://aclanthology.org/2021.emnlp-main.779/) · [SSD](https://proceedings.mlr.press/v235/dao24a.html)
- P35 指针决定输出 token 分类，P18 修改 attention 概率。GA-SRM 保留原 LM Head，不使用当前未知目标 V 选择槽。P56 定义机制，P57-A 证实生产正确性，P57-B 通过相同初始节点表和写规则对 A2 比较支持或拒绝收益主张。 [P35 STOP](../../../P35_factorized_structured_head/reports/P35_decision.md) · [P57-A](../../reports/P57A_decision.md)

{notice} 当前结论按实测单 Seed 评价，公开相关工作的比较不构成广义首创证明。
""")
gates=table(("预注册项","结果"),((k,"PASS" if v else "FAIL") for k,v in decision["checks"].items()))
details=[]
if decision["status"] in ("GO","STOP"):
    target=endpoint["pairs"]["A2"]
    left=gen["arms"]
    st=gen["pairs"]
    ab=st["C2:A4"]["unique"]
    p=st["C0:A0"]["proxy_mae_common"]
    details=[
        ("1–5",f'长 V Top-1 {ci(target["V_from129_top1"],True)} pp，门槛+3 pp。长V NLL优势 {ci(target["V_from129_nll_advantage"])} nat。超长V只162标签，完整边 {ci(target["edge"],True)} pp。'),
        ("6–9",f'对无记忆A1有小的长V Top-1信号，对同参数A2无预注册收益。A4消融的C2差 {ci(ab,True)} pp，A3与A4的长V Top-1差仅 {ci(endpoint["pairs"]["A4"]["V_from129_top1"],True)} pp。检索精确度为工程信号。'),
        ("10–14",f'A3 C0/C2为{left["A3:C0"]["unique"]}/{left["A3:C2"]["unique"]}个；C0相对A2点估计相同，CI跨越−2pp。C2训练外相对A2 {ci(st["C2:A2"]["novel"],True)} pp，几何比{n(st["C2:A2"]["geometry_ratio"])}。C0共同覆盖相对A0的代理上界{n(p["ci"][1],4)} eV/atom越过0.05门槛。'),
        ("15–18",f'A1/A2/A3活跃训练时间近似相等。实际C2吞吐相对A0为{n(st["C2:A0"]["throughput_ratio"])}。C2相对A0 {ci(st["C2:A0"]["unique"],True)} pp，相对W3 {ci(st["C2:W3"]["unique"],True)} pp。'),
        ("19–21","语法读址在实现上可以独立消融。受控收益未达到预注册门槛，不支持将GA-SRM认定为第二核心算法，也不放行P58。"),
    ]
write("decision",f"""
# P57-B 判定 · {decision["status"]}

**{notice}** {spend}

{gates}

{table(("关键比较","长 V Top-1 pp","长 V NLL 优势","超长V pp","全部V pp","完整边 pp"),long_rows)}

{table(("解码和对照","A3−对照合理唯一 pp","训练外唯一 pp","几何比","吞吐比"),paired)}

{table(("问题","实测答复"),details)}

Seed42 的请求级区间不能外推为训练 Seed 级稳定性。只有全部预写条件联合通过才值得申请 P58。物性是固定 MLIP 代理。历史 K=2、W3 为外部生成参考，均在本轮相同请求上直接评价。

[完整阶段目录](../README.md) · [预注册](P57B_preregistered_analysis.md)
""")

with (OUT/"P57B_experiment_summary.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["group","cell","n","syntax","parser","full_CIF","reasonable","unique","novel",
                "eform_proxy_mae","geometry","unique_per_min","status"])
    for x,a in gen["arms"].items():
        w.writerow(["generation",x,a["n"],a["syntax"],a["parser"],a["reconstructed"],a["reasonable"],
         a["unique"],a["novel"],a["property"]["mae"],a["geometry"],a["reasonable_unique_per_min"],"RECORDED"])
    for x,vv in decision["checks"].items():
        w.writerow(["gate",x,*[""]*10,"PASS" if vv else "FAIL"])
    w.writerow(["decision","P57B",*[""]*10,decision["status"]])
names=re.findall(r"^\d+\. `(reports/P57B_[\w.]+)`",(HERE/"protocol.md").read_text(),re.M)
assert len(names)==19 and all((HERE/name).is_file() for name in names)
lis="\n".join(f"- [{Path(name).name}]({name})" for name in names)
(HERE/"README.md").write_text(f"""# GA-SRM P57-B · Seed42

**{decision["status"]}。{notice}** {spend}

{table(("对照","长V Top-1 pp","NLL 优势","超长V pp","全部V pp","完整边 pp"),long_rows)}

{table(("解码与对照","合理唯一 pp","训练外合理唯一 pp","几何比","吞吐比"),paired)}

[判定](reports/P57B_decision.md) · [SHA256](SHA256SUMS) · [输入锁](manifests/frozen.json) · [资源](logs/gpu_invocation.json)

## 交付物

{lis}

本阶段不写入父阶段。开销、数据及原始样本和失败保留在本目录。复现应从原预注册新建目录和资源审批开始，以免覆盖本次结果。P57-A 封存代码详见 [原文](../reports/P57A_architecture_implementation.md) 和 [原预注册草案](../reports/P57B_training_preregister.md)。
""")
print(decision)
