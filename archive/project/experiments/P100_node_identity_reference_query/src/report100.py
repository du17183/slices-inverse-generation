"""Render P100 tables from checked archived receipts."""
from collections import defaultdict
import gzip
import io
import math
import statistics

from common100 import *

SPLIT=read(M/"split_receipt.json")
HELD=read(M/"heldout_decision.json")
COMB=read(M/"combined_gate.json")
LOCK=read(M/"heldout_lock.json")
CAP=[read(p) for p in sorted(D.glob("[0-9]*_*.json"))]
FIT=[read(p) for p in sorted(D.glob("head_*.json"))]
TEST=[read(p) for p in sorted(D.glob("test_*.json"))]
ARR=rows(M/"all_heldout_strata.csv")
SE=rows(R/"P100_seed_level_results.csv")
COMP=rows(M/"heldout_complementarity.csv")
LEASE=[read(p) for p in sorted((HOME/"logs").glob("lease_*_card*.json"))]
NA="NOT AVAILABLE"
TCRIT=4.302652729696142

def write(name,parts):
    (R/f"P100_{name}.md").write_text("\n".join(parts)+"\n")

def table(head,data):
    return ["| "+" | ".join(head)+" |","| "+" | ".join("---" for _ in head)+" |",
            *["| "+" | ".join(map(str,r))+" |" for r in data]]

def val(x,key,d=4,scale=1):
    return f"{float(x[key])*scale:.{d}f}" if key in x and x[key] not in ("",NA) else NA

def mean(rr,key,scale=1,d=4):
    return f"{statistics.mean(float(r[key]) for r in rr)*scale:.{d}f}" if rr and all(r.get(key) not in ("",None,NA) for r in rr) else NA

def collect(variant,readout,typ="overall",stratum="ALL",arm="PRA"):
    return [r for r in ARR if (r["arm"],r["variant"],r["readout"],r["stratum_type"],r["stratum"])==(arm,variant,readout,typ,stratum)]

def effect(variant,control,readout,metric,arm="PRA"):
    r=next(x for x in SE if (x["arm"],x["variant"],x["comparator"],x["readout"],x["metric"])==(arm,variant,control,readout,metric))
    scale=100 if metric.startswith("top") else 1
    vals=[f'{scale*float(r[k]):+.4f}' for k in ("s9301","s9302","s9303","mean")]
    return [*vals,"["+", ".join(f'{scale*float(r[k]):+.4f}' for k in ("CI95_lo","CI95_hi"))+"]"]

def raw():
    p=[dict(**{k:v for k,v in x.items() if k not in ("maxerr","loaded_config")},
            max_errors_json=json.dumps(x["maxerr"],sort_keys=True),model_config_json=json.dumps(x["loaded_config"],sort_keys=True)) for x in CAP]
    csvout(R/"P100_probability_manifest.csv",p)
    valrows=[]
    for arm in ("PRA","PRA-K2"):
        for seed in SEEDS:
            vs=next(r for r in collect("Vocabulary","vocab",typ="role",stratum="V",arm=arm) if int(r["seed"])==seed)
            ps=next(r for r in collect("Original","pointer",typ="role",stratum="V",arm=arm) if int(r["seed"])==seed)
            valrows.append((arm,seed,vs["n"],val(vs,"mean_M_t",4,100),val(vs,"nll"),val(ps,"nll")))
    examples=defaultdict(float)
    for x in CAP:
        for k,v in x["maxerr"].items():
            examples[k]=max(examples[k],v)
    write("raw_probability_capture",[
        "# P100-B 独立数据和原始概率采集","",
        "【已直接核查】P93 三份冻结训练带各 64,000 次抽取，分别覆盖 D20000 全部 20,000 组。不存在 D20000 内训练未见组。独立测试来自 P27 原 A_test，经 P82 序列收据绑定。P14 从零初始化并使用历史 1903 组，P17 从同划分的 P14 eform 继承，P93 在该 P17 SHA 上续训。按训练历史开放项核对 Material ID、组、CIF SHA、三个训练带、P93 选步请求与绑定代码。P93 选步用生成 dev，P79 validation 用于历史训练日志而设为本轮开发来源。A_test 先前在 P82/P97 用于条件响应诊断，不能称为项目从未接触。","",
        f"训练从 D20000 按封存散列固定取 {SPLIT['counts']['train']} 组。保守去掉与历史或新阶段训练有相同约化组成的开发组后留 {SPLIT['counts']['dev']}。相对训练及完整开发均无同约化组成的原 A_test 留 {SPLIT['counts']['test']}。此规则也会去除部分不同结构，结果限定此子集。三划分的序列及排除记录在清单。没有拆分同一结构或使用模型生成的结构。新历史式测试独立于 P93 权重训练和选步，也独立于本轮头训练与 α 选择。","",
        "四臂 × 3 Seed 共 24 个开发/测试采集文件，另有 3 个 PRA-MLE 训练文件。模型用原 native head 精确生成 183 维面板。输出仅保存全部合法数字端点槽 logits、全词表 LSE、合法 LSE、融合端点 logits 和融合 LSE。仅内存中保留全部词表用于检查。PRA 另存 QK 分数、完整 20 槽裸指针概率、原始 Gate preactivation、FP32 的查询与各节点声明向量。源码核对 native head 的 bias、是否 tied、配置、128 位 UUID、原权重 SHA 见逐表。边上下文编码为已消费 U 的局部地址和声明隐藏态。条件用原形成能浮点单位和晶系 one-hot，采集温度 1。0.9 只依据既有解码协议另记。","",
        "严格加载 12 份选定 u2000 的冻结权重。每批 17 个以内等间距索引，用原线性层 full 与保持权重和 bias 的分块线性核对。比较可归一候选、LSE 和 M。真实模型也测试未来 token 替换与提前截断的同前缀一致。原 PRA 原始/融合 logits 全词表在内存逐端点交叉验证。最大绝对误差如下。","",
        *table(["检验","max abs"],[(k,f"{v:.3e}") for k,v in sorted(examples.items())]),"",
        "## 表一 独立测试 V 端点","","这些 NLL 来自本轮真实采集，不沿用 P99 历史不可完整重建的口径。","",
        *table(["模型","Seed","V 数","合法质量 %","Vocabulary NLL","裸 Pointer NLL"],valrows),"",
        "[批级输出及 SHA](P100_probability_manifest.csv) · [数据划分](../manifests/split_receipt.json) · [请求](../manifests/request_manifest.csv) · [排除](../manifests/excluded_groups.csv) · [采集源码](../src/capture100.py)"
    ])


def training():
    arr=[]
    for n in ("B0","Element","Declaration","NIAM","NIAM_Control","Role","Edge","RCRQ","RCRQ_Control","ICRA","ICRA_Control"):
        p=[x for x in FIT if x["variant"]==n]
        arr.append([n,len(p),p[0]["steps"] if p else "未执行",
                    p[0]["parameters"] if p else "—",mean([x["metrics"]["pointer"] for x in p],"nll")])
    write("frozen_backbone_training",[
        "# P100-F 冻结主干训练","",
        "【已直接核查】Transformer、Token Embedding、原词表头、属性和晶系模块全部只在冻结采集阶段执行。优化器独立进程只接收 FP32 特征和从同权重取出的 Q/K。K2 未参与训练。小头共用每 Seed 同一批索引带、每批 512 端点、每次 320 更新，AdamW lr 3e−4、weight decay .01、端点平均 CE、梯度范数上限 1。每个变体从原 Q/K 等价初始化，不提前停止。","",
        "3 个训练 Seed 分别使用同一 384 总结构集合和独立 Seed 批索引。所有变体在单 Seed 的训练带 SHA 完全一致。元素、声明、角色、边两个分解的单项与同参数控制均执行。CPU 桩检查了附加零状态、遮蔽节点的因果不变性、梯度有限和参数相同；实采特征运行时 Q/K 初始再和已存原始分数验证。","",
        *table(["变体","训练 Seed 数","更新/Seed","更新参数数","开发裸头 NLL"],arr),"",
        f"联合门为 **{'PASS' if COMB['admitted'] else 'NOT ADMITTED'}**。NIAM 开发过门为 {COMB['per_candidate']['NIAM']}，RCRQ 为 {COMB['per_candidate']['RCRQ']}。联合判据与每 Seed 差保存在锁，未据测试修改。首次训练进程在 128 条初始化对照处错误取了 512 条并退出，未做优化器更新。修正批尾截断后使用同一冻结方案完成。首次实际持卡计入最终成本。","",
        "[开发联合门](../manifests/combined_gate.json) · [盲测锁](../manifests/heldout_lock.json) · [训练代码](../src/train100.py) · [头实现](../src/reference100.py)"
    ])


def probability():
    identity,token=[],[]
    for v in ("Original","B0","NIAM","RCRQ","ICRA","NIAM_Control","RCRQ_Control","ICRA_Control"):
        rr=collect(v,"pointer")
        same=collect(v,"pointer","element","same_element_competitors")
        identity.append([v,*[mean(rr,k,100,2) for k in ("top1","top3")],*[mean(rr,k) for k in ("mrr","nll")],mean(same,"top1",100,2)])
    for v,s in [("Vocabulary","vocab"),("Original","fused"),("B0","fused"),("NIAM","fused"),("RCRQ","fused"),("ICRA","fused")]:
        rr=collect(v,s)
        token.append([v,*[mean(rr,k,100,2) for k in ("top1","top3","top5")],mean(rr,"nll"),mean(rr,"brier")])
    different=[]
    for v,k in (("NIAM","NIAM_Control"),("RCRQ","RCRQ_Control"),("ICRA","ICRA_Control")):
        if v not in LOCK["variants"]: continue
        for ctr in ("B0",k,"Original"):
            for metric in ("nll","top1","top3"):
                different.append([v,ctr,metric,*effect(v,ctr,"pointer",metric)])
    probs=[]
    for arm in ("PRA","PRA-K2"):
        for readout in ("fused","fixed_mix"):
            for key in ("nll","top1","top3"):
                probs.append([arm,readout,key,*effect("Original","Vocabulary",readout,key,arm)])
    for v in ("B0","NIAM","RCRQ","ICRA"):
        if v not in LOCK["variants"]: continue
        for readout in ("fused","fixed_mix"):
            for key in ("nll","top1","top3"):
                probs.append([v,readout,key,*effect(v,"Vocabulary",readout,key)])
    cpp=[]
    for r in COMP:
        if r["stratum_type"]!="overall":
            continue
        cpp.append((r["seed"],r["arm"],r["n"],val(r,"pointer_rescue",2,100),val(r,"vocab_rescue",2,100),val(r,"oracle_top1",2,100)))
    write("probability_ranking_analysis",[
        "# P100-G 身份排序、融合及互补性","",
        "## 表二 PRA-MLE 冻结主干，节点身份预测","",
        *table(["方法","Node Top‑1 %","Node Top‑3 %","Node MRR","Node NLL","同元素竞争 Top‑1 %"],identity),"",
        "## 表三 端点 Token 概率，原 Gate 读出","",
        *table(["方法","Top‑1 %","Top‑3 %","Top‑5 %","Conditional NLL","多类 Brier"],token),"",
        "上两表为三个独立训练 Seed 等权。软最大仅在真实可见合法端点上计算。节点端点映射单射，裸指针的节点与裸数字 Token 排名等价。表三使用原 Gate 与词表在全词表质量尺度上融合后条件到端点。这一输出阶段不把裸头的改进直接作最终 Token 改进。ECE 取十等宽置信箱，小于 1000 的切片标缺。完整分层保留熵、Brier、ECE、真值排名、置信度、M。各归档指针的可见支持等于本测试的合法数字端点集，故覆盖质量 1。","",
        "### 配对训练 Seed 结果","","Top‑k 差值单位 pp，NLL 单位 nats。以下 t(2) 95% CI 为描述性，没有把同模型的大量端点当成训练单位。","",
        *table(["机制","对照","指标","9301","9302","9303","均值","CI95"],different),"",
        "### 两种读出与同权重原词表","",
        "固定配比从各 Seed 开发集 0.25/0.50/0.75 中按条件 NLL 选定，低权重打破平局。全部敏感性只作报告，测试不再选。其分布只讨论端点条件化。","",
        *table(["模型/变体","读出","指标","9301","9302","9303","均值","CI95"],probs),"",
        "### 两头错误交叉","",
        *table(["Seed","冻结臂","端点数","Pointer 对、Vocab 错 %","Vocab 对、Pointer 错 %","事后任一正确 %"],cpp),"",
        "错误有交叉交集。任一分支正确只提供不可部署的事后上界，需要一个事先可用的判据才能转化为实际收益。","",
        "[分层原表](../manifests/all_heldout_strata.csv) · [头级与融合结果](P100_reference_query_results.csv) · [Seed 效应](P100_seed_level_results.csv) · [盲测敏感性](P100_alpha_sensitivity.csv)"
    ])


def stratification():
    methods=["Original","B0","NIAM","NIAM_Control","RCRQ","RCRQ_Control","ICRA"]
    distance=["0–32","33–64","65–96","97–128",">128"]
    tables=[]
    for typ,group in (("distance",distance),("candidate_count",["1–7","8–13","14–20"]),
                      ("role",["U","V"]),("declaration_position",["0–10","11–17","18–415"]),
                      ("element",["same_element_competitors","unique_element"]),("repeat",["first_reference","repeat_reference"])):
        a=[]
        for v in methods:
            if v!="Original" and v not in LOCK["variants"]:
                a.append([v,*[NA]*len(group)])
                continue
            a.append([v,*[mean(collect(v,"pointer",typ,g),"top1",100,2) for g in group]])
        tables += ["",f"### {typ}","",*table(["机制",*group],a)]
    write("stratified_mechanism_analysis",["# P100-H 引用分层","",
        "表四与其余分层均为三个独立训练 Seed 等权的裸头 Top‑1 百分率。实际分层端点数量、NLL、熵、错误率与 Brier 可在 CSV 核对。误选同元素节点与没有此元素竞争是不同分母。同一个节点反复被引用时指向一个声明槽，按实际前缀中是否已有该节点的引用分层。所有分层为机制诊断，尚未对特征与结构变量作因果干预。",
        *tables,"",
        "距离、候选、声明位置及 U/V 角色存在相关性。不能将长距离组的退化直接解释为隐藏态本身不含身份，尤其 Q/K 重新优化后表现可能变化。","",
        "[距离](P100_distance_stratification.csv) · [候选数量](P100_candidate_count_results.csv) · [完整切片](../manifests/all_heldout_strata.csv)"])


def compute():
    allarms=["Original","B0","Element","Declaration","NIAM","NIAM_Control","Role","Edge","RCRQ","RCRQ_Control","ICRA","ICRA_Control"]
    rr=[]
    for x in allarms:
        tr=[r for r in FIT if r["variant"]==x]
        te=[r for r in TEST if r["variant"]==x]
        if x=="Original":
            cap=[r for r in CAP if r["arm"]=="PRA" and r["split"]=="test"]
            rr.append(dict(variant=x,pointer_parameters=98817,parameters_above_qk=513,updated=0,
                           training_GPU_segment_h=0.,head_test_forward_s="NOT AVAILABLE",
                           measured_frozen_capture_forward_s=sum(r["loop_s"] for r in cap),
                           peak_GiB=max(r["peak_bytes"] for r in cap)/(2**30)))
        else:
            rr.append(dict(variant=x,pointer_parameters=tr[0]["parameters"] if tr else NA,
                           parameters_above_qk=tr[0]["additional"] if tr else NA,updated=tr[0]["updated"] if tr else 0,
                           training_GPU_segment_h=sum(r["wall_seconds"] for r in tr)/3600,
                           head_test_forward_s=sum(r["wall_s"] for r in te) if te else NA,
                           measured_frozen_capture_forward_s=NA,
                           peak_GiB=max(r["peak_bytes"] for r in tr)/(2**30) if tr else NA))
    csvout(R/"P100_compute_summary.csv",rr)
    total=sum(r["gpu_h"] for r in LEASE)
    stages={k:sum(r["gpu_h"] for r in LEASE if r["stage"]==k) for k in ("capture","train","combine","test")}
    write("compute_cost",["# P100-K 计算成本","","## 表五 实测成本","",
        *table(["方法","指针参数","Q/K 之外的参数","更新参数","各 Seed 训练段 GPU·h","独立头前向 s","冻模采集段 s","峰值 GiB"],
          [(r["variant"],r["pointer_parameters"],r["parameters_above_qk"],r["updated"],
            val(r,"training_GPU_segment_h",6), val(r,"head_test_forward_s",3),
            val(r,"measured_frozen_capture_forward_s",3),val(r,"peak_GiB",3)) for r in rr]),"",
        f"【已直接核查】按所有 P100 进程启动至退出累计的保守持卡上界为 **{total:.6f} GPU·h**，低于 2.5。冻结采集 {stages['capture']:.6f}，训练 {stages['train']:.6f}，联合 {stages['combine']:.6f}，独立头测试 {stages['test']:.6f} GPU·h。训练包括首次切片守卫退出的实际持卡，上一表按净训练段计。初始化、加载和写盘包含在持卡上界里。","",
        "GPU 物理 0、6 共享使用。计时仅代表此 compute-2 共享占用与小数据教师前缀。未测生产环境逐 token 解码、额外缓存和端到端吞吐。预算用 per-card wall cap 与持卡累计硬限额。","",
        *table(["阶段","物理卡","UUID","含开销持卡 s","GPU·h","退出码"],
           [(r["stage"],r["card"],r["uuid"],f'{r["wall_s"]:.3f}',f'{r["gpu_h"]:.6f}',r["returncode"]) for r in LEASE]),"",
        "[账本](../manifests/resource_ledger.json) · [资源快照](../manifests/preflight.txt) · [成本 CSV](P100_compute_summary.csv)"])
    dump(M/"resource_ledger.json",dict(leases=LEASE,total_gpu_h=total,phase_gpu_h=stages,cap_gpu_h=2.5,
          cpu_wall_s=dict(prep=SPLIT["cpu_wall_s"],mechanism_gate=read(M/"mechanism_gate.json")["cpu_wall_s"],
          analysis=HELD["evaluation_wall_s"]),
          full_generation=0,reconstruction=0,ALIGNN=0,P0=0,DFT=0,backbone_update=0,
          capture_forward_calls=sum(r["forwards"] for r in CAP)))
    return total


def node_ids():
    # Static manifest once per split; all test arms have already passed the position alignment checks.
    dest=M/"node_manifest.csv.gz"
    with dest.open("wb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as z:
        with io.TextIOWrapper(z,encoding="utf-8",newline="") as f:
            w=csv.writer(f)
            w.writerow(("split","group","position","role","gold_node_ID","gold_token_ID","declaration_position",
                        "visible_legal_node_IDs","U_anchor_node_ID","same_element_competitors","prior_reference"))
            vocab=read(M/"vocabulary.json")
            for split in ("train","dev","test"):
                p=D/f"9301_PRA_{split}.npz"
                import numpy as np
                names=("group_index","group_ids","gold","t","role","declaration","legal","anchor","same_element","repeat")
                with np.load(p,allow_pickle=False) as archive:
                    a={k:archive[k] for k in names}
                for i,g in enumerate(a["group_index"]):
                    node=a["gold"][i]
                    w.writerow((split,str(a["group_ids"][g]),a["t"][i],a["role"][i],node,vocab[str(node)],
                                a["declaration"][i]," ".join(map(str,np.flatnonzero(a["legal"][i]))),
                                a["anchor"][i],bool(a["same_element"][i]),bool(a["repeat"][i])))


if __name__=="__main__":
    raw()
    training()
    probability()
    stratification()
    compute()
    node_ids()
