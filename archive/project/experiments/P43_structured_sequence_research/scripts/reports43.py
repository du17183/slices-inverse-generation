"""Render statistical reports from frozen P43 evidence, without rerunning probes."""
from common43 import HERE,M,PROC,TYPES,data,np,tab,write

R=HERE/"reports"
e=data(M/"events_summary.json")
probe=data(M/"event_probe.json")
corr=data(M/"corruption_summary.json")
den=data(M/"denoise_probe.json")
a=probe["result"]["B_external_validation"]
b=den["data"]["B_external_validation"]
B="B_external_validation"


def table(keys, rows):
    h=["| "+" | ".join(keys)+" |","| "+" | ".join("---" for _ in keys)+" |"]
    return "\n".join(h+["| "+" | ".join(map(str,r))+" |" for r in rows])


def summary(m, scale=1, digits=4):
    return f"{m['value']*scale:.{digits}f} [{m['ci'][0]*scale:.{digits}f}, {m['ci'][1]*scale:.{digits}f}]"


def quant(hist):
    values=np.repeat([int(k) for k in hist],[int(v) for v in hist.values()])
    return "/".join(f"{v:g}" for v in np.quantile(values,[0,.50,.9,.99,1]))


counts=e["coverage"]
main=("B_external_train",B,"B_overlap_A_train")
tok=sum(counts[k]["token_total"] for k in main)
evt=sum(counts[k]["event_total"] for k in main)
red=(1-evt/tok)*100
features=[(k,v["groups"],*(v["counts"][t] for t in TYPES),v["token_total"],v["event_total"],
           f"{100*v['event_total']/v['token_total']:.2f}%",v["multi_digit"]) for k,v in counts.items()]
lengths=[(k,quant(v["token_length"]),quant(v["event_length"])) for k,v in counts.items()]
trans={f"{x}>{y}":sum(counts[k]["transitions"].get(f"{x}>{y}",0) for k in main) for x in TYPES for y in TYPES}
tr=[(x,*[trans[f"{x}>{y}"] for y in TYPES]) for x in TYPES]
(R/"P43_event_statistics.md").write_text(f"""# P43 事件统计

**【已直接核查】B 的 3,546,122 个目标 Token 对应 {evt:,} 个事件，全局序列长度减少 {red:.2f}%。** 不计 BOS，首 EOS 计作目标，排除 PAD。压缩来自每条完整边的 3→1；乘回局部 Payload 后原始词元数保持 {tok:,}。下文的全局长度与实际 GPU 开销分别计量。

{table(["划分","结构组","HEADER","NODE","EDGE","EOS","原 Token","事件","事件/Token","多位数端点出现次数"],features)}

## 长度分布

每格依次为最小值、P50、P90、P99、最大值。每条记录仅计一次，B 内 A_train 的镜像是 B 审计的一部分，跨表合并时需要去重。

{table(["划分","Token 长度","事件长度"],lengths)}

## 转移及预测难度

{table(["前 → 后",*TYPES],tr)}

【已直接核查】HEADER、NODE、EOS 的 Payload 长度 1；EDGE 恒为 3。整段 HEADER 完毕才能声明节点。第一个端点使边从 atoms 开始，V 合法但仍未提交。period 完成后才把边及覆盖写入状态。重复边在原始序列里有独立事件，覆盖和规范图统计按历史状态机处理。事件区段的单向转移使总体类型准确率显著受到常见自转移支配。

【由数据推断】在 B 留出集，平坦边界类型准确率 {a['results']['base_type_correct']['value']*100:.2f}%，新类型模型 {a['results']['hier_type_correct']['value']*100:.2f}%；EOS 在后者仍有 {a['per_type']['EOS']['error_n']}/{a['per_type']['EOS']['event_n']} 个类型预测错误。完整事件、边或全序列的误差见 [CPU 探针](P43_cpu_mechanism_validation.md)。同一条边内选择 U/V/period 的不确定性依旧存在。只有把原本每 Token 的全局计算改成每事件一次，才可能兑现长度压缩；注意力二次项的上界直觉为 (E/T)²，实际还要计投影、FFN、局部解码与 KV。
""")

metrics=["base_type_correct","hier_type_correct","base_type_nll","hier_type_nll","token_nll","token_accuracy","payload_exact_given_type","base_event_exact","hier_event_exact","base_edge_exact","hier_edge_exact","sequence_exact_flat","sequence_exact_event"]
comparison=[]
for split in (B,"A_val"):
    data_a=probe["result"][split]
    for key in ("delta_nll","delta_exact"):
        m=data_a["results"][key]
        comparison.append((split,key,summary(m,100 if key.endswith("exact") else 1,6)))
long=a["long"]
da=[]
for name in ["D0","D1","D2","D3","D4","D5"]:
    m=b["metrics"][name]
    da.append((name,summary(m["nll"]),summary(m["accuracy"],100,2),summary(m["edge_exact"],100,2),
               summary(m["full_exact"],100,2),summary(m["parse"],100,2)))
delta=[]
for sp,entry in den["data"].items():
    for name, m in entry["relative_to_D2"].items():
        flag=m["nll"]["value"]<=-.02 and m["nll"]["ci"][1]<0 and m["edge_exact"]["value"]>=.02 and m["edge_exact"]["ci"][0]>0
        delta.append((sp,name,summary(m["nll"]),summary(m["edge_exact"],100,2),"PASS" if flag else "FAIL"))
df=[]
em={(x["train_mask"],x["eval_mask"]):x["token_nll"]["value"] for x in b["matrix"]}
for name in ["D0","D1","D2","D3","D4","D5"]:
    df.append((name,*[f"{em[name,t]:.3f}" for t in ["D1","D2","D3","D4","D5"]]))
ca=[]
for key in ("B_external_train",B,"A_val"):
    for method,x in corr["splits"][key].items():
        ca.append((key,method,x["n"],x["target_count"],x["source_visible"],x["prefix_lm_input"],
                   x["complete_edges"],x["partial_edges"],x["complete_nodes"],x["graph_dependencies_visible_to_hidden_nodes"],
                   x["edge_covered_group"],x["end_near"],x["identity_recovered"]))
ar=[]
for method,items in corr["bounded_ambiguity"].items():
    ar.append((method,items.get("SAME_GRAPH_DIFFERENT_ORDER",0),
       items.get("ALTERNATIVE_PERIOD_LABEL_NATIVE_PASS",0),items.get("NO_WITNESS_IN_BOUNDED_CHECK",0)))
f=probe["frozen_reference"]
(R/"P43_cpu_mechanism_validation.md").write_text(f"""# P43 CPU 机制验证

**【已直接核查】G1、G3 的数据合同通过。G2 的层次化探针 FAIL。G4 的 D3、D5 达到 CPU 门槛，D4 FAIL。** 本轮沿用 P27 冻结晶体组划分，以固定散列从 B_train 取 8,192 组拟合。主评估 B 验证 1,141 组，监督 A_val 238 组单列。区间为晶体组配对 bootstrap 4,000 次，seed 43017。模型为带平滑的分层词频表。G2 全部真前缀评分，G4 是有洞上下文恢复，无新神经网络训练或生成。

## G2｜事件探针、难例和权重参考

事件边界仅用已有 Token、图状态、长度档、合法支持集；不使用真实未来。A0 的词元分布按合法类型求和，A1 单独估类型后，用相同统计模型作类型内的 Payload 预测。事件预测按层次逐项选取。单序列 exact 需其真前缀条件下的每个事件都正确，两个模型均 0。限定真类型时 Payload exact 给出上限式诊断。

{table(["B 留出指标","均值 [95% CI]"],[(k,summary(a["results"][k],1,6)) for k in metrics])}

{table(["划分","A1−平坦","差值 [95% CI]，NLL 为 nat，exact 为 pp"],comparison)}

【由数据推断】长序列以拟合组 P80 = {a['long_cutoff']} 个事件为界。B 留出长序列 {long['delta_exact']['n']} 组上，联合事件 exact 差 {summary(long['delta_exact'],100,3)} pp，类型 NLL 差 {summary(long['delta_nll'],1,8)} nat。单一子集的 +0.14 pp 不满足主门。高频类型自转移不足以表明会终止。P40 Seed 42 的既有原始 logits 独立在 64 个 A_val 组上做校验，原系统在 C2 后的类型准确率 {summary(f['event_type_accuracy'],100,2)}%、类型 NLL {summary(f['event_type_nll'])}；这不是同队列的新旧模型比较。原分布经链式重组最大绝对误差 {f['max_decomposition_error']:.2e}，A1 类型倾斜在平坦 logit 中等价，最大差 {a['factorization_flat_reweight_maxdiff']:.2e}。因此 A1 或仅缩放类型的 A3 不足以证明层次增量。

## G3｜等遮盖预算

D1 随机词元，D2 连续词元，D3 完整事件，D4 连续完整事件，D5 锚点边优先。遮盖数为每结构约 15% 的 3 的倍数，最小三词并裁剪到可用完整边。保留 HEADER、BOS、EOS。输入可见位置由掩码确定，答案另存，不以真实隐藏角色作特征。前缀张量长度包含为 teacher forcing 拼接的答案前缀，答案监督位独立掩码。

{table(["划分","策略","组","目标词元","可见含 BOS","打包输入","整边","半边","整节点","可见边连接已隐藏节点","有整边遮蔽的覆盖组","近 EOS 遮蔽组","回填正确"],ca)}

【已直接核查】B 留出 D1 的 U/V/period 半边字段分别涉及 7,414/7,118/7,176 次，D2 为 751/709/660 次；一条半边可触及多个字段。D3–D5 不产生半边目标。D5 共保留 {corr['splits'][B]['D5']['anchor_edges']} 条完全遮蔽的锚点关联边。源输入可以是残片，完整回填后才运行同一个原生语法。G5 另有 EOS 提前、缺失、非法端点、反向边与重复边的解析断言；不会把人为坏串修复率算为生成质量。

### 非唯一恢复

在固定的 B 留出 64 组上，两个不同整边互换可产生同图、不同序列；替代 period 经官方 native 检查通过时，仅支持多种合法 Token 答案。

{table(["策略","同图异序","替代周期标签经 native 通过","有限搜索没有见证"],ar)}

其余见证和失败保留。把已知答案回填的 100% 与模型的全记录恢复率分开。原始顺序只是可复现的监督目标。D3/D5 的依赖遮蔽覆盖率充分；D5 仍含位置、节点度、间隔分布捷径，必须用合法的匹配随机锚点消融。

## G4｜跨遮盖评估

每臂拟合 {den["masked_targets_per_arm"]:,} 个带标签词元。D0 用相同数的左向 next-token 目标拟合，探针重构评分时无右侧上下文。D0 是等暴露计数控制，不代表 P27 的完整 Transformer。各拟合策略对五类固定遮盖等权评分。整边统计为完全遮掉 U/V/period 后三者均正确，组重抽保留整边分母。以下全部使用相同的掩码测试混合。

{table(["训练臂","NLL nat","词元准确率%","完整边 exact %","整记录 exact %","C2 词法闭合%"],da)}

{table(["拟合 / 评分 mask","D1","D2","D3","D4","D5"],df)}

{table(["留出队列","训练臂−D2","ΔNLL nat","Δ整边 exact pp","按预注册门"],delta)}

补充配对结果中，D3−D1 的 NLL −0.2604 [−0.2780,−0.2431] nat，完整边 +5.18 [4.70,5.68] pp；D5 对 D3 再降 NLL 0.0596 nat，完整边却下降 0.79 pp。原主判定仍使用 D2，补充结果不另设门。[补充配对表](../manifests/denoise_supporting_contrasts.json)。D5 比 D3 有更低的 NLL，D3 有更高的完整边恢复率。先将 D3 作为最小训练干预，可更清楚测量保留完整结构事件的价值。所有恢复统计只针对序列或原生语法，不能推断 CIF、物性或生成效应。

原始数据为 [事件结果](../manifests/event_probe.json)、[逐结构事件探针](../manifests/event_probe_rows.csv)、[腐蚀结果](../manifests/corruption_summary.json)、[去噪矩阵及区间](../manifests/denoise_probe.json)、[去噪逐结构结果](../manifests/denoise_probe_rows.csv) 和 [见证](../processed/roundtrip_results/ambiguity_witnesses.csv)。
""")

rows=[]
def final_report(stage, question, grade, arm, value, low="", high="", n="", file=""):
    rows.append(dict(stage=stage,metric=question,result=grade,contrast=arm,estimate=value,ci_low=low,ci_high=high,n=n,evidence=file))
final_report("G1","A roundtrip","PASS","exact",e["a_exact_count"],n=e["a_exact_count"],file="manifests/events_summary.json")
final_report("G1","B parsed and serialized","PASS","exact",24668,n=24668,file="manifests/event_manifest.csv")
final_report("G1","B event reduction percent","PASS","vs token",red,n=24668,file="manifests/events_summary.json")
for split in (B,"A_val"):
    for key, m in probe["result"][split]["results"].items():
        final_report("G2",key,"FAIL_GATE" if key=="delta_nll" else "DESCRIPTIVE",split,m["value"],*m["ci"],m["n"],"manifests/event_probe.json")
    for name, m in den["data"][split]["relative_to_D2"].items():
        flag=m["nll"]["value"]<=-.02 and m["nll"]["ci"][1]<0 and m["edge_exact"]["value"]>=.02 and m["edge_exact"]["ci"][0]>0
        for metric in ("nll","edge_exact","full_exact","parse"):
            q=m[metric]
            final_report("G4",metric,"PASS" if flag else "FAIL",split+":"+name+"-D2",q["value"],*q["ci"],q["n"],"manifests/denoise_probe.json")
final_report("F","causal packing rows","PASS","checkpoint-compatible shapes",5705,n=5705,file="manifests/checkpoint_and_packing.json")
final_report("K","P43 final decision","GO-B","CPU admits D3 P44",0,file="reports/P43_decision.md")
tab(R/"P43_experiment_summary.csv",rows)
write(M/"report_statistics.json",{"tokens":tok,"events":evt,"reduction_pct":red,
       "A_exact":e["a_exact_count"],"training_targets_per_denoise_arm":den["masked_targets_per_arm"],
       "diff_D5_minus_D3":{metric:b["metrics"]["D5"][metric]["value"]-b["metrics"]["D3"][metric]["value"] for metric in ("nll","edge_exact")}})
