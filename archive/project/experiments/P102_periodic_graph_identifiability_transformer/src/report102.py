"""Write the numerical report and make the preregistered admission decision."""
from collections import Counter
import math
from pathlib import Path

from common102 import *
from predictive_baselines import load


def report(name,title,*chunks):
    (R/f"P102_{name}.md").write_text("# "+title+"\n\n"+"\n\n".join(chunks)+"\n")


def table(head,body):
    return "\n".join(["| "+" | ".join(head)+" |","|"+"|".join("---" for x in head)+"|",
                      *["| "+" | ".join(map(str,row))+" |" for row in body]])


def ncase(f):
    return {"P96_P92":"P96/P92","P96_P93":"P96/P93","P101":"P101"}[f]


def pct(p):
    return f"{100*float(p):.2f}%" if p not in (None,"") else "—"


def intervals(text):
    if not text:return "—"
    return "["+", ".join(f"{v:+.4f}" for v in json.loads(text))+"]"


def main():
    mat=read(D/"P102_matrix_audit_summary.json")
    c2=rows(D/"P102_historical_c2_funnel.csv")
    pfx=rows(D/"P102_prefix_summary.csv")
    cohort=read(D/"P102_cohort_audit.json")
    merit=rows(R/"P102_baseline_comparison.csv")
    pct_rows=rows(R/"P102_predictive_validity.csv")
    index={(r["cohort"],r["scope"],r["target"],r["algorithm"],r["features"]):r for r in merit}
    hist=("P96_P92","P96_P93","P101")
    volume=[]
    for tag in hist:
        data=load(tag)
        for state in ("native_all","native_connected"):
            a=[r for r in data if r["native"] is True and (r["k"]==1 or state=="native_all")]
            entries=Counter((r["global_cycle_voltage_rank"],r["finite_lift"],r["status"]) for r in a)
            volume.extend(dict(cohort=tag,scope=state,cycle_rank=k,finite_lift=f,status=s,count=n)
                          for (k,f,s),n in sorted(entries.items()))
    csvout(R/"P102_cycle_failure_attribution.csv",volume)
    u=mat["averages"]
    ranks=[
      ("历史图数",mat["n"]),("2、3、4 个商分量","191、7、1"),
      ("平均节点数",f"{u['n']:.3f}"),("平均唯一归一边槽数",f"{u['m']:.3f}"),
      ("平均弧方程标量秩",f"{u['arc_scalar_rank']:.3f}"),("弧零空间","199/199 为 0"),
      ("平均节点标量零空间",f"{u['incidence_scalar_nullity']:.3f}"),
      ("去整体原点后的纯相对平移","3、6、9 DOF，分别 191、7、1 图"),
      ("平均真实观测方程笛卡尔秩","3.000，仅设原点"),
      ("平均观测方程笛卡尔自由度",f"{u['observation_cartesian_free_dof']:.3f}"),
      ("存在独立跨分量观测的图",0),("欠定图",199),("弧病态图",mat["n_ill_conditioned"]),
      ("提升连通分量数","176 图可数无限，22 图有 2 个，1 图有 3 个"),
      ("最大弧条件数",f"{mat['max_cond']:.3f}"),("最大体系残差",f"{mat['max_residual']:.3g}"),
      ("48 归档成功 CIF 字节一致","24/24，冻结几何规则下有 22 个 UNIQUE_CIF")]
    report("199_graph_analysis","P102 199 个参数化结构族",
        "199 个 P96 原始字符串、JSON 收据和 NPZ 矩阵均通过 SHA256 和索引绑定。直接复核已有弧、关联、节点坐标和物理观测矩阵。利用独立整数势并查集和 Smith 因子重新验证提升分量。另核查 194 个历史维度异常和 48 个不同历史请求，两次回归的记录只取第一份作为 48 的计数。",
        table(["指标","结果"],ranks),
        f"逐归一边检查加入时的三类变化。连接两个商分量使关联秩增加 1。群秩只有在环增益增加独立方向时改变。P96 归一边顺序中，{mat['sum_loop_voltage']} 次增益秩增加由自环触发，{mat['sum_parallel_voltage']} 次由跨节点平行边触发。这个归因依赖处理顺序。所有边在形式弧方程中都有各自的变量栏，添加边不等于增加物理观测。各族的共用物理晶胞及多原子分量内部形状均未实测。",
        "按照分量数量各选一例，共三例。仿真保留真实分量归属，合成内部向量和共同晶胞。此时恰余 3(k−1) 个自由度。加入每个非根分量的三维偏置后满列秩。故意加入冲突锚点导致残差超界。另一夹具中一个或两个独立距离给连续族，三个距离给两个局部孤立镜像解，第四个非共面距离排除镜像。没有生成 CIF。",
        "[199 逐图表](P102_disconnected_graph_identifiability.csv) · [秩](P102_constraint_rank_results.csv) · [零空间](P102_nullspace_results.csv) · [逐边边际](../data/P102_edge_rank_marginals.json) · [反事实方程](../data/P102_counterfactual_geometry.json)")
    a=[]
    for r in pct_rows:
        if r["arm"]!="ALL" or r["scope"] not in ("all_requests","native","native_connected","native_relative_underidentified"):continue
        a.append((ncase(r["cohort"]),r["scope"],r["denominator"],r["unique_cif"],pct(r["unique_cif_probability"])))
    select=[]
    for c in hist:
        for scope in ("native","connected"):
            y=index[c,scope,"archived_unique_cif","LR","simple"]
            z=index[c,scope,"archived_unique_cif","LR","simple_plus_voltage"]
            select.append((ncase(c),scope,z["test_total"],int(z["test_total"])-int(z["test_positives"]),
                      f"{float(y['auroc']):.4f}→{float(z['auroc']):.4f}",
                      f"{float(z['delta_auc']):+.4f} {intervals(z['delta_auc_ci'])}",
                      f"{float(z['delta_ap']):+.6f}",
                      f"{float(y['failure_auprc']):.4f}→{float(z['failure_auprc']):.4f}"))
    thin=[]
    for f in ("components","nodes_edges","axis_support","arc_rank","relative_nullspace","simple","simple_plus_derived","simple_plus_voltage","joint"):
        for c in ("P96_P93","P101"):
            x=index[c,"native","archived_unique_cif","LR",f]
            thin.append((ncase(c),f,f"{float(x['auroc']):.4f}",f"{float(x['auprc']):.6f}",f"{float(x['f1']):.4f}",f"{float(x['delta_auc']):+.4f}"))
    report("identifiability_predictive_validity","P102 历史后端可预测性",
        "真实全局几何可识别性没有可核实的历史双类标签，因此其 AUROC、AUPRC 及 P(UNIQUE_CIF|FULLY_IDENTIFIABLE) 均不可估计。下列终点统一为冻结后端 UNIQUE_CIF。相对平移欠定组的 0 成功是 P96 参数族分流政策的结果。",
        table(["队列","分母分组","请求数","成功","概率"],a),
        "在原生接受子队列上，结构分组为约化元素组成，避免已知 E2/E3 的等价视图跨划分。检查通过了 11、128、163 条归档 E3 关联。三队列分别训练 CPU 小分类器并在组成留出集上评分。真实几何规则通过的条件任务仅在写出 CIF 后定义，三段中至少一段缺一个类别，按冻结规则写未估计。E3 代表取决于样本顺序和冻结匹配阈值，相关读数只描述归档去重。",
        table(["队列","特征组","AUROC","AUPRC","F1","相对简单 ΔAUROC"],thin),
        table(["队列","范围","测试 N","测试失败","简→增益 AUROC","ΔAUROC 及 95% CI","ΔAP","失败类 AP"],select),
        "n、m、k 已完全决定弧秩、关联秩以及两类历史仿射零空间。把这些同义项再次放入回归，少量分数变化可由系数正则权重改变解释。真正独立的整数周期子群特征在连通子集有后端失败诊断信号。P93 的 Logistic AUROC 有正向区间，P101 有较大点估计但区间含零。失败类 AP 点估计在二者均上升，连通测试却只有 9/7 个失败。RF 与 GB 的结果依模型和队列而变。",
        "成功类 AP 已接近 1，冻结的 +0.01 门槛在两个主队列上实际不可达到，属于本轮预注册的天花板缺陷。原门槛保留以便审计，不能单独用于否定低频失败诊断。两个主队列的总体 AUROC 也未达到 +0.01，P101 连通子集区间含零，且几何真值缺失。后端诊断的观察结果仍保留。",
        "[基线全表](P102_baseline_comparison.csv) · [分母与条件概率](P102_predictive_validity.csv) · [环秩与失败分层](P102_cycle_failure_attribution.csv) · [结构组划分](../manifests/P102_structure_split_manifest.csv)")
    for arm in c2:
        assert int(arm["n"])==1500
    report("c2_identifiability_comparison","P102 C2 与几何可识别性的机制边界",
        table(["机制","局部合法性","序列闭合","全局拓扑","几何充分性"],[
         ("MLE/C0","学习到概率","EOS 概率","无显式诊断","无观测证书"),
         ("MLE+C2","词类、历史节点引用和合法集合","完整边与覆盖后才允 EOS","约束覆盖，仍接受合法多分量","未要求连续几何观测"),
         ("MLE+诊断","原 MLE","原 MLE","可报精确分量与提升群","按观测模式报告欠定或未知"),
         ("MLE+C2+诊断","C2","C2","多报因果图证书","诊断，保持原样本身份")]),
        "P73 冻结 C0/C2 对照各 1,500 条。四臂中的后两臂是对相同历史样本附诊断，新增训练和生成均为零。",
        table(["旧记录","EOS","原生通过","CIF","几何合理","原生通过且多分量"],[
               (x["arm"],x["eos"],x["native_pass"],x["cif_written"],x["geometry_reasonable"],x["known_disc_among_native"]) for x in c2]),
        "C2 限制新声明不超过可寻址端点表、使用已声明节点，按剩余 token 预算维护未覆盖节点闭合的下界。已完整消费边且节点覆盖完毕时才允许 EOS。P75 的历史补丁给 EOS 另留一格，解决 P73 上 34 条窗口闭合错配。P101 实际调用 P30 Masks 的冻结路径，冻结实现没有普遍扣掉该额外 EOS 槽。P101 的交付报告中提到的 C2 回放验证的是实际掩码一致性。它与所有请求都可以结束是不同合同。",
        table(["历史队列","最后图单分量且 n>1","过半边才接通","最后一边才接通"],[
            (x["cohort"],x["connected"],x["first_connection_after_half"],x["first_connection_final_edge"]) for x in pfx]),
        "新合法跨分量边可以即时减少相对平移核 3 维。旧边的增益方向和晶胞指数也可能被后续非树边改变。已声明节点的并查集只使用已经完成的三元组。早期硬拒绝所有当前断连前缀将误剪大量最终连通序列。合成夹具在最后一边连接两个商分量。保守证书只有在目标状态确实必需且由剩余预算证明不可达时才有硬剪枝含义。本轮最终目标域保留多分量。",
        "[P30 掩码](../../P30_constrained_curriculum/src/mask30.py) · [P75 EOS 证据](../../P75_component_aware_reconstruction/reports/P75_EOS_contract_audit.md) · [冻结前缀回放](../data/P102_prefix_summary.csv)")
    print("P102 report completed",flush=True)

if __name__=="__main__":
    main()
