"""Render the P94 audit and decision from the joined and certified evidence."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from integrity import ARMS, HOME, LABEL, SEEDS, PROXIES

REL92="../../P92_structured_transformer_architecture"
REL93="../../P93_pra_k2_synergy_validation"
REL76="../../P76R_bsp_evaluation_and_training"
PRA_PAIRS=("PRA-MLE−MLE","PRA-K2−K2")
PAIRS=(*PRA_PAIRS,"K2−MLE","PRA-K2−PRA-MLE")
NAMES=tuple(LABEL[x] for x in ARMS)
NOT="NOT AVAILABLE"

STAGE={"request_started":"启动","normal_readout":"SLICES 读出","syntax":"语法","parse":"Parser",
       "native":"原生图","full":"最终 CIF","reasonable":"合理","unique":"合理唯一","novel":"共同库外合理唯一",
       "ALIGNN_joint":"ALIGNN 联合","P0_joint":"P0 联合"}
METRIC={"unique":"合理唯一率","novel":"共同库外合理唯一率","ALIGNN_joint":"ALIGNN 联合产出",
        "P0_joint":"P0 联合产出","long_ref":">96 Token NTP Top-1","decode_ms":"解码延迟"}


def get(name):
    return json.loads((HOME/"manifests"/name).read_text())


D=get("aggregation.json")
R=get("pointer_summary.json")["summaries"]
CELLS=D["pipeline"]
F=D["factorial"]


def cell(seed,arm):
    return next(r for r in CELLS if r["seed"]==seed and r["arm"]==arm)


def present(r,n):
    return next(x for x in r["funnel"] if x["stage"]==n)


def show(v,d=2):
    return NOT if v is None else f"{v:.{d}f}"


def signed(v,d=2):
    return NOT if v is None else f"{v:+.{d}f}"


def interval(v):
    return "["+", ".join(signed(x) for x in v)+"]"


def table(header,rows):
    return "\n".join("| "+" | ".join(str(i).replace("|","/") for i in r)+" |"
        for r in [header,["---"]*len(header),*rows])+"\n"


def md(name,parts):
    (HOME/"reports"/f"P94_{name}.md").write_text("\n\n".join(t.strip() for t in parts if t)+"\n")


def tally(k,arm):
    return sum(present(cell(s,arm),k)["n"] for s in SEEDS)


def total_props(arm,p):
    return [cell(seed,arm)["property"][p] for seed in SEEDS]


def funnel_table():
    labels=("parse","full","reasonable","unique","novel","ALIGNN_joint")
    return table(("方法",*(STAGE[k]+" %" for k in labels)),
          [(a,*(f"{100*tally(k,a)/1500:.2f}" for k in labels)) for a in NAMES])


def integrity():
    items=[]
    for r in CELLS:
        head=r["funnel"][0]
        items.append((r["edition"],r["seed"],r["arm"],head["n"],present(r,"full")["n"],present(r,"reasonable")["n"],
                      present(r,"novel")["n"],present(r,"ALIGNN_joint")["n"],present(r,"P0_joint")["n"]))
    with (HOME/"manifests/P94_endpoint_inputs.csv").open(newline="") as f:
        entries=list(csv.DictReader(f))
    n=sum(r["parent_seal_verified"]=="True" for r in entries)
    receipt=get("dft_binding_audit.json")
    return ["# P94 数据完整性核查",
      "【已直接核查】P92 七个正式 C2 case 共 2,100 行，P93 十二格共 6,000 行。各格内 Request ID 和 Sample ID 唯一，"
      "同一 Seed 四臂共用 500 个 Request ID 用于配对。合计 1,500 个不同的 P93 逻辑请求身份，来自三个独立训练 Seed。"
      "生成块与请求条件、RNG、模型权重、原始字符串、重构与评分身份均逐行对齐。18 个不同权重文件复算 SHA。",
      f"【已直接核查】{n:,} 个端点相关输入逐文件比对 P92/P93 封存 SHA。最终 CIF 与同位点 JSON 的元素、分数坐标和晶胞"
      "在导出舍入容差内一致。CIF 通过关联到原始几何记录。ALIGNN 同时核对预测记录与样本键，P0 逐行核对原重构记录的 eform_proxy。"
      "用原索引顺序和双向匹配关联复算 E3 类与共同库外联合判定。P93 历史 CSV 全部主指标一致。0 条丢行或键冲突。",
      table(("历史轮次","Seed","方法","请求","CIF","合理","库外唯一","ALIGNN联合","P0联合"),items),
      f"【已直接核查】{receipt['generated_files']} 个生成结构文件与 P76R 的 {receipt['label_structures']} 个 DFT 标签结构按相同"
      "排序紧凑 JSON 身份比较，直接匹配为 0。原评价记录也无将 DFT 标签绑定到新生成端点的键。匹配到旧参考库的多晶型"
      "不能接收参考计算的 DFT 标签。缺失、超时、参考库不确定均留在分母。",
      "[逐请求数据](P94_recomputed_per_request_results.csv) · [输入哈希](../manifests/input_sha256.csv) · "
      f"[DFT 标签绑定审计](../manifests/dft_binding_audit.json) · [原始冻结]({REL93}/README.md)"]


def funnel():
    pool=[]
    for a in NAMES:
        before=1500
        for k in STAGE:
            if k.endswith("_joint"):
                before=tally("novel",a)
            now=tally(k,a)
            pool.append((a,STAGE[k],now,show(now/15),before,show(100*now/before)))
            before=now
    per_seed=[(s,a,STAGE[r["stage"]],r["n"],show(r["pp"]),r["previous"],show(r["conditional"]))
              for s in SEEDS for a in NAMES for r in cell(s,a)["funnel"]]
    pairs=[]
    for s in SEEDS:
        for label in PAIRS:
            a,b=label.split("−")
            pairs.append((s,label,*(signed(present(cell(s,a),k)["pp"]-present(cell(s,b),k)["pp"]) for k in STAGE)))
    failures=[]
    recon=[]
    for a in NAMES:
        flags=Counter()
        why=Counter()
        for s in SEEDS:
            flags.update(cell(s,a)["flags"])
            why.update(cell(s,a)["reconstruction_reasons"])
        needed=("NO_EOS","PARSER_FAIL","NATIVE_GRAPH_REJECT","CIF_RECONSTRUCTION_FAIL","GEOMETRY_UNREASONABLE","DUPLICATE_E3",
                "REFERENCE_MATCH_E3","MATCH_UNRESOLVED","ALIGNN_NOVEL_CLASS_MISS","P0_NOVEL_CLASS_MISS",
                "WATCHDOG_STAGE_UNKNOWN","ALIGNN_PREDICTION_MISSING","P0_PREDICTION_MISSING")
        failures.append((a,*(flags[k] for k in needed)))
        recon.append((a,why["ARRAY_SHAPE_NOT_ALIGNED"],why["TYPE_ERROR"],why["LINEAR_ALGEBRA_ERROR"]))
    diag=[]
    for a in NAMES:
        by={}
        for s in SEEDS:
            for q in cell(s,a)["reconstruction_strata"]:
                qkey=q["dimension"],q["group"]
                v=by.setdefault(qkey,[0,0])
                v[0]+=q["total"]
                v[1]+=q["full"]
        for (typ,level),(n,k) in sorted(by.items()):
            diag.append((a,typ,level,n,k,show(k*100/n)))
    tokens=[]
    for s in SEEDS:
        for label in ("K2−MLE","PRA-K2−PRA-MLE"):
            a,b=label.split("−")
            weights=[cell(s,k)["validation_nll"] for k in (b,a)]
            top=[next(q["ntp_top1"] for q in R if q["seed"]==s and q["arm"]==k and q["dimension"]=="overall") for k in (b,a)]
            tokens.append((s,label,show(weights[0],4),show(weights[1],4),signed(weights[1]-weights[0],4),
                           show(top[0]*100),show(top[1]*100),signed((top[1]-top[0])*100)))
    return ["# P94 生成成功漏斗",funnel_table(),
      "【已直接核查】PRA-MLE 相对 MLE 的原生图通过数 **−1**，最终 CIF **+54**，合理唯一 **+52**。"
      "PRA-K2 相对 K2 的原生图通过数 **+20**，最终 CIF **+45**，合理唯一 **+48**。"
      "原生图到 CIF 的条件成功率分别为 MLE **92.42%**、PRA-MLE **96.14%**、K2 **96.54%**、PRA-K2 **98.29%**。"
      "归因的主要分界是进入几何重构后，合理性过滤只再损失极少端点。",
      "【已直接核查】K2−MLE 原生图少 32 条，CIF 多 30 个。PRA-K2−PRA-MLE 原生图少 11 条，CIF 多 21 个。"
      "合理重复分别为 MLE 23、K2 25、PRA-MLE 25、PRA-K2 21 条。这个漏斗区分原生 parser、原生图、完整 CIF 和冻结几何，"
      "两个代理均从共同库外类分岔。一个超时在源收据未保存中间状态，计全请求失败，不能推断故障位于 parser 或原生图。",
      table(("方法","阶段","计数","全请求 %","上阶段 N","条件 %"),pool),
      "【已直接核查】下表的整序列 NLL 来自冻结选定权重的验证日志。端点 Top-1 来自固定的 128 结构诊断面板。"
      "K2 的端点变化和属性响应见机制及属性报告。两个教师序列读数无法直接等同于自由生成成功率。",
      table(("Seed","K2 对照","原 NLL","改动 NLL","ΔNLL","原端点Top1%","改动端点Top1%","Δpp"),tokens),
      "## 逐 Seed 阶段",
      table(("Seed","方法","阶段","计数","全请求 %","上阶段 N","条件 %"),per_seed),
      table(("Seed","对照",*(STAGE[k]+" Δpp" for k in STAGE)),pairs),
      "## 失败类型",
      table(("方法","无EOS","Parser失败","原生图拒绝","CIF失败","几何不合理","重复","库匹配","匹配未决",
             "库外ALIGNN未命中","库外P0未命中","超时阶段缺失","ALIGNN缺失","P0缺失"),failures),
      table(("方法","数组维度不符","TypeError","线性代数异常"),recon),
      "【由数据推断】减少最明显的已记录异常是数组维度不符，PRA 在 MLE 路径为 **98→50**，在 K2 路径为 **34→12**。"
      "这些错误来自实际重构回执。生成后图特征的分层和历史出现率能缩小问题范围，无法识别哪项 Token 或周期边造成了故障。",
      table(("方法","诊断维度","层","原生图通过 N","最终 CIF","条件 %"),diag),
      "[逐请求失败及错误文本](P94_failure_attribution.csv) · [原样重构入口](../../../scripts/evaluate.py) · [统计明细](../manifests/aggregation.json)"]


def structure_table():
    rows=[]
    for a in NAMES:
        z=[r for r in D["strata"] if r["edition"]==93 and r["arm"]==a and r["stage"]=="reasonable" and r["stratum"]=="overall"]
        assert len(z)==3
        geom=[cell(s,a)["graph"] for s in SEEDS]
        ary=Counter()
        for r in z:
            ary.update(r["n_arity"])
        rows.append((a,show(mean(r["cif_atoms"] for r in z)),show(mean(r["graph_nodes"] for r in z)),
            show(mean(r["graph_edges"] for r in z)),show(mean(r["mean_degree"] for r in z)),show(mean(r["max_degree"] for r in z)),
            show(mean(r["axis_count"] for r in z)),show(mean(r["structural_events"] for r in z)),
            "/".join(str(ary[k]) for k in ("1","2","3","4+")),
            show(mean(r["e2_unique"] for r in geom)),show(mean(r["e3_unique"] for r in geom)),show(mean(r["geometry_mean"] for r in geom),4)))
    return table(("方法","CIF原子","SLICES节点","去重边","均度","最大度","电压分量轴覆盖","节点+边事件",
                  "一/二/三/多元请求","E2类/Seed","E3类/Seed","几何描述符距离"),rows)


def structural():
    gains=[]
    attr=[]
    for v in D["paired_requests"]:
        if v["pair"] not in PRA_PAIRS:
            continue
        bins=Counter({(z["stage"],z["dimension"],z["stratum"],z["direction"]):z["n"] for z in v["counts"]})
        for stage in ("reasonable","unique","novel"):
            for typ,labels in (("size_bin",("≤4","5–8","≥9")),
                               ("train_formula_bin",("0","1–4","≥5")),("arity_bin",("1","2","3","4+"))):
                for name in labels:
                    g=bins[stage,typ,name,"gain"]
                    loss=bins[stage,typ,name,"loss"]
                    gains.append((v["edition"],v["seed"],v["pair"],STAGE[stage],typ,name,g,loss,g-loss))
    for z in D["matched"]:
        c=z["categories"]
        attr.append((z["edition"],z["seed"],z["pair"],"候选" if z["side"]==0 else "对照",z["E3_1to1"],z["E2_1to1"],
                     *(c.get(k,0) for k in ("DIRECT_E3_SAME_SLICES","DIRECT_E3_DIFFERENT_SLICES","NEW_COMPOSITION_TO_OTHER_ARM",
                                                "NEW_E2_AND_E3_AMONG_CERTIFIED","NEW_E3_WITH_SHARED_E2","E2_UNRESOLVED_FOR_NEW_E3",
                                                "E2_UNAVAILABLE_FOR_NEW_E3","E3_UNRESOLVED"))))
    return ["# P94 结构多样性归因",structure_table(),
      "【已直接核查】在配对请求由不计唯一转为合理唯一的记录中，PRA-MLE−MLE 的净增 52 个里，"
      "≥9 原子 **+55**、5–8 **+2**、≤4 **−5**。PRA-K2−K2 的 48 个是 **+42、+3、+3**。"
      "两路基线产出本来就偏向大结构。这个结果定位增量发生在哪些结构中，无法识别以节点数为干预变量的收益。"
      "D20000 未出现的约化组成净增 **+55 / +39**，训练只出现 1–4 次的组成 **−3 / +10**，低频优势未在两路复现。",
      "【已直接核查】用原 P10 电压图等价验证与冻结 P65 双向 E3 匹配逐 Seed 查见证。"
      "E3 的非传递容差关系以直接见证和最大一对一匹配同时报告。"
      "不同 SLICES 但匹配到同一三维结构的条目已分开。这里的「另一臂未见组成」与「D20000 未见组成」是两个基线。"
      "边和度来自归一化图。轴覆盖为输入电压分量的记述统计，基变换下不作为等价证据。几何距离是已封存的标准化描述符距离。",
      table(("轮次","Seed","配对","侧","E3共有一对一","E2共有一对一","同串E3","异串E3","另臂无组成",
             "可证域新E2+E3","已知E2新E3","E2未决","E2缺失","E3未决"),attr),
      "【由数据推断】PRA 两路在 E2/E3 类数上增加。几何平均距离从 MLE 的 0.3895 到 PRA-MLE 的 0.3847，"
      "从 K2 的 0.3925 到 PRA-K2 的 0.3879。覆盖类更多与平均几何差异扩大是不同命题。"
      "同一 Seed 内的跨臂无见证只描述这两个生成目录，不代表在所有历史结构库中全局新颖。",
      "## 按配对请求翻转分层",
      table(("轮次","Seed","配对","阶段","维度","分层","新增","损失","净增"),gains),
      "[全量结构分层](P94_structure_stratification.csv) · [跨臂逐代表 E2/E3 证书](../manifests/structure_certificates.json) · "
      "[新增和损失的逐 Request ID](../manifests/aggregation.json)"]


def ptr_rows(dim,arms=NAMES):
    keys=("ntp_top1","ntp_top3","oov_index_top1","non_index_top1","pointer_top1","pointer_top3","pointer_top5")
    out=[]
    groups={}
    for q in R:
        if q["dimension"]==dim and q["seed"] in SEEDS and q["arm"] in arms:
            groups.setdefault((q["arm"],q["stratum"]),[]).append(q)
    for (a,name),g in groups.items():
        def center(k,scale=1):
            v=[q[k] for q in g if q[k] is not None]
            return show(mean(v)*scale,4 if scale==1 else 2) if v else NOT
        out.append((a,name,sum(q["n"] for q in g),*(center(k,100) for k in keys),center("pointer_entropy_nats"),
                    center("normalized_pointer_entropy"),center("pointer_max_probability",100),center("uniform_top1",100),
                    center("gate_mean",100),center("gate_variance"),center("fusion_minus_off",100),center("fusion_minus_key_permutation",100)))
    return table(("方法","分层","引用数","NTP Top1%","NTP Top3%","不可寻址%","非索引%","指针Top1%","指针Top3%","指针Top5%",
                  "熵 nats","熵/log(n)","指针最高概率%","均匀Top1%","Gate%","Gate方差","开启−关闭真值pp","开启−逆序真值pp"),out)


def pointer_report():
    aux=[]
    for a in ("PRA-MLE","PRA-K2"):
        for s in SEEDS:
            for q in R:
                if q["arm"]==a and q["seed"]==s and q["dimension"] in ("role","overall"):
                    aux.append((s,a,q["stratum"],show(q["projected_true_key_l2"],3),show(q["projected_keys_mean_cosine"],4),
                        show(q["gate_on_ntp_correct"]*100,3),show(q["gate_on_ntp_incorrect"]*100,3),
                        show(q["gate_on_pointer_correct"]*100,3),show(q["gate_on_pointer_incorrect"]*100,3)))
    return ["# P94 Pointer 机制回算",
      "【已直接核查】128 个冻结留出结构/Seed 的端点真值、声明输入位置、候选掩码与归一化概率一致。"
      "同 Seed 四臂比较相同教师前缀。NTP 是融合之后的全词表得分，PRA 的裸指针只在可见节点间排名。"
      "普通模型的指针列无定义，历史 NTP Top-5 缺失。此处 Top-k Recall 指一个端点真值进入候选 Top-k。",
      ptr_rows("distance"),
      "## 可见节点数",
      ptr_rows("candidates",("PRA-MLE","PRA-K2")),
      "## 结构事件与同权重读出",
      ptr_rows("role",("PRA-MLE","PRA-K2")),
      table(("Seed","方法","角色","投影键 L2","可见键余弦","NTP对 Gate%","NTP错 Gate%","指针对 Gate%","指针错 Gate%"),aux),
      "【已直接核查】大候选集合的裸指针 Top-1 更低，原始熵随支持规模增大。归一化熵和均匀命中率显示部分下降来自候选数本身。"
      "距离×候选交叉表也保存，长距离裸指针变弱不等于原模型丢失长距信息。PRA−MLE 的融合 >96 Top-1 仅 **+0.09 pp**，"
      "PRA-K2−K2 **+0.03 pp**。K2 加到 PRA 后，裸指针 >96 Top-1 从 **9.13% 到 13.70%**，"
      "其三 Seed 差为 **+4.57 pp**（95% CI [−0.65, +9.80]），融合 >96 Top-1 却 **−1.82 pp**（[−2.41, −1.23]）。"
      "两种读出衡量不同的概率，裸指针排序改善未传递给实际生成头。",
      "【已直接核查】同权重关闭指针后，原冻结教师前缀端点的平均真值概率回升。可见键逆序使真值概率进一步下降。"
      "这两项说明可见节点的身份可被利用，原融合的平均端点分布依然弱于主干。U 与 V 的 Gate 差异跨三个 Seed 出现，V 更高。"
      "PRA-MLE 的 U/V 平均 Gate 约 **0.030% / 7.70%**，PRA-K2 约 **0.047% / 9.96%**。"
      "方向证据只对应记录中的 U/V，元素声明、周期标签、EOS 等位置的原始 Gate 未保存。",
      "【当前无法识别】未保存完整主干 Hidden State、Query 张量或属性置换后的裸指针分布。"
      "现有投影 Key 范数和余弦可用于描述相似度，无法分离位置衰减、Query 错配及未观测混杂。"
      "指针路由本身对合法端点做凸混合，同时等比缩小非指针词的原始概率。P92 自由前缀中边阶段被 C2 拒绝的 EOS 为 **1,855→281**，"
      "第二端点超出候选字典仅 **39→33**。V 阶段的 C2 支持本来就是端点，EOS 会被 C2 屏蔽。"
      "教师前缀中可与 EOS 竞争的 U 门很小。P92 线索无法区分已训练主干、自由前缀分布变化和门控的直接因果作用。",
      f"[逐 Seed 615 行机制表](P94_pointer_distance_results.csv) · [原始 PRA 混合实现]({REL92}/src/models92.py:169) · "
      f"[P92 历史前缀回放]({REL93}/reports/P93_historical_PRA_attribution.md)"]


def pooled_property():
    out=[]
    for a in NAMES:
        p,prev=(total_props(a,k) for k in PROXIES)
        n=sum(x["novel"] for x in p)
        val=[q for q in D["disagreement"] if q["edition"]==93 and "pair" not in q and q["arm"]==a and q["subset"]=="novel"]
        scored=sum(q["n"]-q["missing_pair"] for q in val)
        diff=sum(q["ALIGNN_only"]+q["P0_only"] for q in val)
        out.append((a,n,show(100*sum(q["novel_hit"] for q in p)/n),show(100*sum(q["novel_hit"] for q in prev)/n),
                    show(100*diff/scored),show(sum(q["novel_hit"] for q in p)/15),show(sum(q["novel_hit"] for q in prev)/15)))
    return table(("方法","共同库外类","ALIGNN条件命中%","P0条件命中%","类分歧%","ALIGNN联合%","P0联合%"),out)


def properties():
    props=[]
    for c in CELLS:
        if c["edition"]==92 and c["arm"] not in ("MLE","K2","PRA-MLE"):
            continue
        for p,q in c["property"].items():
            props.append((c["seed"],c["arm"],p,q["requests"],q["n_scored"],q["raw_hits"],q["unique"],q["unique_hit"],q["novel"],q["novel_hit"],
                 show(q["joint"]),show(q["novel_hit_conditional"]),show(q["values_mean"],4),show(q["median"],4),show(q["sd"],4),
                 "/".join(show(v,3) for v in q["quantiles"]),show(q["mae"],4),
                 f'{q["under"]}/{q["in_window"]}/{q["over"]}'))
    split=[]
    for q in D["effects"]:
        v=q["decomposition"]
        a=q["strata_overlap"]
        b=q["exact_formula_overlap"]
        split.append((q["seed"],q["pair"],q["proxy"],signed(v["delta_pp"]),signed(v["structure_pp"]),signed(v["conditional_hit_pp"]),
                      a["common_cells"],a["left_supported"],a["right_supported"],signed(a["common_pct_pp"]),
                      b["common_cells"],b["left_supported"],b["right_supported"],signed(b["common_pct_pp"])))
    con=[(q["seed"],q["arm"],show(q["all_token_condition_swap_nll_delta"],5),show(q["endpoint_condition_swap_nll_delta"],5))
            for q in R if q["dimension"]=="overall"]
    dissent=[(q["seed"],q["arm"],q.get("pair","—"),q["subset"],q["n"],q["both"],q["ALIGNN_only"],q["P0_only"],q["neither"],
              q["missing_pair"],show(q["disagreement_pct_scored"])) for q in D["disagreement"]
             if q["edition"]==93 and ("pair" not in q or q["pair"] in PRA_PAIRS)]
    return ["# P94 属性控制与代理分歧",
      pooled_property(),
      "【已直接核查】PRA-MLE 的共同库外类增多，但这些类的 ALIGNN 条件命中由 798/1247 降到 825/1307。"
      "PRA-K2 相对 K2 也从 855/1309 降到 884/1363。这两路增加的联合产出主要来自结构数量。"
      "P92 中更明显，ALIGNN 库外类条件命中 161/251→157/269，上侧窗外样本 80→105，故结构增加而联合率下降。",
      "【由数据推断】P93 PRA-MLE 相对 MLE，合理结构的 ALIGNN 平均值近乎持平（约 −0.773），标准差由 0.292 到 0.295，"
      "MAE 0.2961→0.2995。P0 平均由 −0.578 到 −0.573，标准差由 0.339 到 0.352，MAE 0.4495→0.4584。"
      "两者均出现较多高于窗口的输出；对应比较的结构数量也增加。组成/规模条件标准化变化随 Seed，不能归结为统一的均值偏移或单一组成偏差。",
      "【已直接核查】K2 加到 PRA 时，三个 Seed 的教师前缀条件交换 NLL 罚分都提高，说明融合模型在该探针更依赖真属性输入。"
      "固定目标下 ALIGNN 联合变化 **+6.20、+5.60、0.00 pp**，P0 为 **+5.20、+7.00、−3.60 pp**。"
      "三 Seed 区间跨零。PRA→PRA-K2 的 ALIGNN MAE 0.2995→0.2930，P0 MAE 0.4584→0.4576。"
      "输出结构池和属性条件的作用难以进一步分离。"
      "PRA 两路的代理分歧率在合理或库外池整体下降，新增 E3 及已有 E3 组的细目如下，样本构成不同。",
      table(("Seed","方法","代理","全请求","可评分合理","原始命中","唯一","唯一类命中","库外唯一","库外类命中","联合%",
             "库外条件%","均值","中位数","SD","P05/25/50/75/95","MAE","低/窗内/高"),props),
      "## 联合率的算术拆分",
      "令 \(n\) 为库外合理唯一率、\(h\) 为该类条件命中率。\(\Delta(nh)=\Delta n\,\bar h+\bar n\,\Delta h\)。"
      "可评分缺失保留在相应类别分母。输出结构分层使用两臂重叠格的合并样本权重，没有把后置组成看成控制变量。"
      "精确约化组成层仅覆盖交集，未重叠格的数量和原始计数均保留。",
      table(("Seed","对照","代理","联合Δpp","结构项pp","条件项pp","结构/组成层","左共同N","右共同N","共同标准化Δpp",
             "同配方层","左共同N","右共同N","同配方Δpp"),split),
      "## 代理的匹配与分歧",
      table(("Seed","方法","对照","子集","N","双命中","仅ALIGNN","仅P0","双失","不完整","分歧%"),dissent),
      "【已直接核查】合理集合用逐结构两代理命中，唯一和库外用同一 E3 类两代理是否各有任一成员命中。"
      "类内不同成员分别命中与同一结构双命中是两种事件。P76R 的 D1 真实参考验证中，ALIGNN 主窗口精确率 "
      "**71/89＝79.78%**，未过 80% 预先门槛。P0 的主窗精确率为 **75/87＝86.21%**，上游数据重叠并未完全排除。"
      "P76X 属探索性评价。P92/P93 生成端点没有经同一端点绑定的独立 DFT 标签。",
      "## 目标条件的可识别范围",
      table(("Seed","方法","整序列置换 ΔNLL","端点置换 ΔNLL"),con),
      "**MULTI-TARGET RESPONSE NOT IDENTIFIABLE**。P93 自由生成目标固定为 −1.00±0.35 eV/atom。"
      "留出结构的条件置换是预测敏感性，不估计自由生成斜率，也不直接读取指针的条件响应。"
      "P82 四目标历史面板只含历史方法，D20000 MLE/K2 的斜率分别为 0.9474/0.8298，用作历史背景。",
      f"[D1 评价器核查]({REL76}/reports/P76R_evaluator_validation.md) · "
      "[P82 四目标](../../P82_large_scale_conditional_control_replication/reports/P82_multitarget_condition_control.md) · "
      "[P76X 探索边界](../../P76X_bsp_exploratory_pilot/reports/P76X_final_decision.md) · "
      "[代理分歧 CSV](P94_proxy_disagreement.csv)"]


def factor_summary():
    return table(("指标","单位","PRA主效应 [Seed 95%]","K2主效应 [Seed 95%]","交互 [Seed 95%]"),[
        (name,"ms/请求" if key=="decode_ms" else "pp",
         *(signed(F[key][w]["mean"])+" "+interval(F[key][w]["seed_ci"]) for w in ("PRA","K2","PRA×K2")))
        for key,name in METRIC.items()])


def factorial():
    rows=[]
    for key,variants in F.items():
        for k,q in variants.items():
            rows.append((METRIC.get(key,"合理率"),k,", ".join(signed(v) for v in q["each"]),signed(q["mean"]),
                         show(q["sd"]),interval(q["seed_ci"]),interval(q["request_ci"]) if "request_ci" in q else NOT))
    return ["# P94 PRA × K2 完整因子拆分",factor_summary(),
      "【已直接核查】PRA 主效应按两支训练目标平均。K2 主效应按两支结构架构平均。交互先在每个 Seed 做差上差。"
      "结构合理唯一和库外产出受益较稳，ALIGNN 的两个主效应及交互区间均跨零。P0 的探索性 PRA 主效应为 +2.00 pp，"
      "它评价的是联合事件，无法区分条件控制与结构产出。PRA×K2 在各 Seed 的 ALIGNN 交互为 −2.20、+1.20、+1.40 pp。"
      "点估计接近加和，跨训练 Seed 区间仍容纳正负交互。PRA 的结构增益在有无 K2 的路径上均出现。",
      table(("指标","因子效应","9301/9302/9303","均值","Seed SD","Seed95%","请求95%辅助"),rows),
      "【当前无法识别】请求重抽只反映同权重请求变异。区间按三 Seed 的 t(2) 汇总，多个探索性指标未用于确认性筛选。"
      "长距和推理延迟没有封存同口径请求重抽样带。P93 既有主检验和 Holm 家族保留原结论。"]


def computational():
    columns=("seed","arm","params","pointer_params","mtp_params","decode_ms","case_ms","event_seconds","cpu_mask_seconds",
             "cpu_update_seconds","peak_gib","pointer_cache_bytes","train_cuda_s","aux_tokens","cpu_recon_aggregate_s","cpu_recon_times_missing",
             "decode_reasonable_unique_per_min","decode_alignn_joint_per_hour","decode_p0_joint_per_hour")
    rows=[tuple(show(r[k],3) if isinstance(r[k],float) else r[k] for k in columns) for r in D["cost"]]
    paired=[]
    for a,b in ((*[p.split("−") for p in PRA_PAIRS],["PRA-K2","PRA-MLE"])):
        v=[next(r["decode_ms"] for r in D["cost"] if (r["seed"],r["arm"])==(s,a)) for s in SEEDS]
        w=[next(r["decode_ms"] for r in D["cost"] if (r["seed"],r["arm"])==(s,b)) for s in SEEDS]
        other=("decode_reasonable_unique_per_min","decode_alignn_joint_per_hour","decode_p0_joint_per_hour")
        deltas=[mean([r[k] for r in D["cost"] if r["arm"]==a])-mean([r[k] for r in D["cost"] if r["arm"]==b]) for k in other]
        paired.append((a+"−"+b,show(mean(v)),show(mean(w)),signed(mean(v)-mean(w)),signed(100*(mean(v)/mean(w)-1)),
                       *(signed(x) for x in deltas),"/".join(signed(i-j) for i,j in zip(v,w))))
    return ["# P94 推理、训练与重构成本归因",
      table(("对照","改动ms","基准ms","Δms","相对%","合理唯一/分Δ","ALIGNN联合/小时Δ","P0联合/小时Δ","逐Seed msΔ"),paired),
      "表内吞吐是以 GPU 采样墙钟为分母的折算，分子取后来确认的合理或代理命中端点。"
      "每格 CPU 重构 worker 时长是各任务累计，任务并行且采样、重构、ALIGNN 流水重叠。"
      "完整端到端每臂耗时 NOT AVAILABLE。组级延迟和训练启动次序受共享负载和预热影响。",
      table(columns,rows),
      "【已直接核查】原代码在每步计算 512→96 的 Query 与 Key（各 98,304 FLOPs，乘加计 2），"
      "key 是否写入由新节点声明决定。每步做 20 槽的 96 维点积（3,840 FLOPs）及标量 Gate（1,024 FLOPs），"
      "共约 **201,472 FLOPs/活跃批行步**，另含 mask、softmax、全词表归一化和融合。缓存只有投影 Key，"
      "无独立 Value 投影。PRA 的 98,817 额外参数和 **154,160 B/20 请求批**额外缓存记录已对账。"
      "K2 辅助块的 3,152,384 参数参与训练，正式 C2 前向只取主头。CPU 掩码与更新计时是冻结采样器区段，"
      "PRA-K2 的这两项均值较 K2 略低。",
      "【当前无法识别】原日志保存整批 CUDA Event、墙钟和索引缓存体积。Query/Key、Softmax、Gate、更新、"
      "Python 调度和 GPU kernel 的独立实测耗时 NOT AVAILABLE。理论投影算量不能解释全部观测差异。",
      f"[原指针源码]({REL92}/src/models92.py:159) · [P93 成本账本]({REL93}/reports/P93_training_results.md) · "
      "[解码计时位置](../../P86_large_scale_transformer_innovation_search/src/generate86.py:29)"]


def next_table():
    return table(("候选","直接或推断证据","独立缺陷定位","若复议的证伪指标","决策"),[
        ("Long-Range Pointer","裸指针远距变弱，融合远距约持平","真值概率低于同权重关闭，远距与结构收益关系未立","匹配门和预算的长距 Top-k 及库外联合","STOP"),
        ("Property-Conditioned Pointer","条件进入现有隐变量，裸指针属性置换未保存","无法识别指针的独立条件失灵","同前缀置换裸指针与自由生成多目标响应","STOP"),
        ("Multi-Scale Reference","短距与候选数关联，长距层仍混有结构角色","缺少距离路由改变产出的独立证据","对固定窗口/PRA 的远距与结构吞吐","STOP"),
        ("PRA-K2 联合预测","交互 +0.13 pp，区间跨零，K2 不直接读指针","未识别协同缺陷","三 Seed 对普通组合的因子交互、保护与成本","STOP"),
    ])


def recommendation():
    return ["# P94 下一阶段算法准入 · STOP",next_table(),
      "【已直接核查】原 PRA 在固定教师前缀上的平均端点真值概率在融合后低于同权重关闭切换。打乱同一批可见键产生进一步退化。"
      "可见索引选择不是随机填充，也没有呈现端点真值概率或长程检索上的整体优势。"
      "U/V 门控有稳定差异，条件属性已进入共享隐变量。结构收益主要落在下游重构的签名变化，缺少从概率分量到端点的受控干预桥梁。",
      "【由数据推断】普通 PRA 可保留为结构生成增强消融。当前四个方向没有同时满足独立缺陷、可测试的端点改进机制和计算代价三个门槛。"
      "P95 独立算法准入 0 项。P93 的 CONDITIONAL GO 用于描述小幅正式效应，P94 的 STOP 用于决定是否新开 PRA 架构试验。",
      "【当前无法识别】如需解释这批历史结果，唯一具有鉴别力的后续问题是保留原 Gate 与合法端点支持，"
      "用主干在该支持上的条件分布替代学习的指针分布，观察它是否复现 CIF 增益。"
      "这个反事实将针对身份检索与整体端点概率质量变化，适合作为因果归因对照。"
      "若未来单独获准，比较同权重关闭、原 PRA、该质量对照和 K2，固定同一 C2 与计算预算。"
      "原 PRA 优于质量对照的预期需要从全请求合理唯一率和共同库外联合率同时看到，失败时终止。当前证据只支持保留这一可证伪问题。",
      "由源码，对合法索引 \(i\)，原输出为 \((1-g)p_i+g\pi_i\)。保持原合法索引总质量 \(m\le1\) 且原 Gate 的重分配给出 "
      "\((1-g)p_i+gm\pi_i\)。它逐点不超过原融合的真值概率，因此直接按同一个 Gate 做质量保持无法修复观测的平均概率下降。"
      "该推导只对应词表预筛选输出。top-k/top-p 之后还需重新验证绝对概率。",
      "[同权重 Pointer 诊断](P94_pointer_mechanism_analysis.md) · [正式因子效应](P94_factorial_effects_reanalysis.md)"]


def final():
    answers=[
        "【已直接核查】主要在原生图之后的 CIF 重构。PRA-MLE 原生图 −1、CIF +54。PRA-K2 对 K2 是 +20、+45。",
        "【已直接核查】≥9 个 CIF 原子贡献两路净增的 +55/+42，≤4 与 5–8 的细分见结构分层。基线本来偏大结构。",
        "【由数据推断】D20000 未见组成贡献较多；出现 1–4 次的低频组成在两路净差为 −3/+10，方向不一致。",
        "【已直接核查】两路 E2/E3 类数均增加。异串同 E3 有直接匹配见证，未决保持未决。平均几何描述符距离略降。",
        "【已直接核查】>96 的融合 Top-1 对各自基线分别 +0.09/+0.03 pp，区间跨零。",
        "【已直接核查】裸指针 Top-1 随候选组增大下降，均匀基准也下降。候选数对最终质量的独立作用当前无法识别。",
        "【已直接核查】U/V Gate 有可重复差异。其他事件缺逐位置日志，Gate 差异本身不决定因果。",
        "【由数据推断】增加的库外 E3 类没有更高 ALIGNN 条件命中率。组成层覆盖、偏移与代理误差并存。",
        "【已直接核查】P93 ALIGNN 均值近似持平，PRA-MLE 的 SD 和 MAE 略增，P92 的窗外上侧数量明显上升。",
        "【已直接核查】PRA-MLE 的 P0 均值略向上，SD 和 MAE 略增，PRA-K2 对 K2 的 P0 MAE 近乎持平。",
        "【已直接核查】合理结构和库外类别中分歧率整体降低。真正新增 E3 子组的分歧单列，分布组成有差异。",
        "【已直接核查】K2 增强教师前缀置换敏感性。自由生成固定窗口有条件改善信号，多目标能力当前无法识别。",
        "【已直接核查】PRA-K2−K2 的合理唯一 +3.20 pp，库外合理唯一 +3.60 pp。",
        "【已直接核查】ALIGNN 交互 −2.20/+1.20/+1.40 pp，方向不一致。",
        "【由数据推断】交互点估计接近相加，正负交互仍在区间内，不能据此建立等价。",
        "【已直接核查】Query/Key、密集候选点积、Softmax 和概率融合构成新增计算。原日志无法拆各 kernel。",
        "【由数据推断】适合作为可复验的结构生成增强消融。联合产出门槛、吞吐和条件作用单独披露。",
        "【已直接核查】存在固定前缀的融合校准缺陷。它是不是生成端点瓶颈，当前无法识别。",
        "【由数据推断】没有 P95 立项候选。最有区分性的开放问题是用质量对照拆开身份检索与概率质量转移。",
        "【由数据推断】STOP。归档 PRA 增益和局限，保留 K2 强训练基线及统一 C2 评价，第二创新点另选。"
    ]
    return ["# P94 最终裁决 · STOP",
      "【已直接核查】PRA 可复验的收益出现在原生图通过后的最终 CIF 和合理唯一结构产出。"
      "PRA 的 ALIGNN 联合收益主要由库外结构数带动。K2 加入 PRA 后对两个代理的固定窗口增益跨 Seed 不稳，"
      "现有条件置换不识别自由生成的多目标控制。指针作用有局部反事实证据，尚无法连接到可独立改善联合产出的机制。"
      "P94 全程 CPU，**0 GPU·h**。",
      "## 1 生成漏斗",funnel_table(),"## 2 结构分层",structure_table(),
      "## 3 Pointer 机制",ptr_rows("distance",("PRA-MLE","PRA-K2")),"## 4 属性控制",pooled_property(),
      "## 5 因子效应",factor_summary(),"## 6 下一阶段",next_table(),
      "## 20 问核查结论","\n".join(f"{i}. {x}" for i,x in enumerate(answers,1)),
      "[数据完整性](P94_data_integrity_audit.md) · [漏斗](P94_generation_funnel_analysis.md) · "
      "[结构分层](P94_structural_diversity_attribution.md) · [条件归因](P94_property_control_attribution.md) · "
      "[成本归因](P94_compute_cost_attribution.md) · [P95 准入](P94_next_algorithm_recommendation.md)"]


if __name__=="__main__":
    for k,func in (("data_integrity_audit",integrity),("generation_funnel_analysis",funnel),
                  ("structural_diversity_attribution",structural),("pointer_mechanism_analysis",pointer_report),
                  ("property_control_attribution",properties),("factorial_effects_reanalysis",factorial),
                  ("compute_cost_attribution",computational),("next_algorithm_recommendation",recommendation),
                  ("final_decision",final)):
        md(k,func())
    print("9 REPORTS COMPLETE")
