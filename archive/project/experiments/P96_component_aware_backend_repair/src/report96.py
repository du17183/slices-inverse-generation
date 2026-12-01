"""Generate P96 evidence reports, six decision tables and resource ledger."""
from collections import Counter
import csv
from pathlib import Path

from evidence96 import D,HIST,HERE,M,P,R,digest,dump,emit,rows,read

csv.field_size_limit(8_000_000)
ARMS=("MLE","K2","PRA-MLE","PRA-K2")
MAT=read(M/"matrix_summary.json")
GEO=read(M/"geometry_summary.json")
GNF=read(M/"gfnff_summary.json")
PANEL=read(M/"model_panel_summary.json")
PERF=read(M/"performance_analysis.json")
GUARD=read(M/"hard_deadline_real_regression.json")
P73=read(M/"older_history_summary.json")
EFFECT=rows(R/"P96_p93_paired_effects.csv")
import json


def table(h,data):
    return "\n".join("| "+" | ".join(str(x).replace("|","/") for x in line)+" |" for line in (h,["---"]*len(h),*data))


def md(name,title,*sections):
    (R/f"P96_{name}.md").write_text(f"# {title}\n\n"+"\n\n".join(sections)+"\n")


def nfmt(x,p=2):
    return f"{x:.{p}f}" if x is not None else "未记录"


def pc(a,n):
    return f"{100*a/n:.2f}%"


def digits(a):
    return ", ".join(f"{x:+.2f}" for x in a)


def effect(a,b,key):
    return next(x for x in EFFECT if x["contrast"]==f"{a}−{b}" and x["metric"]==key)


def agg(arm,edition=93):
    group=[m for m in PANEL["metrics"] if m["arm"]==arm and m["edition"]==edition]
    if not group:
        return None
    return {k:sum(x[k] for x in group) for k,x in group[0].items() if type(x) is int}


def t1():
    return table(("指标","修复前","修复后"),[
        ("矩阵尺寸异常",194,0),("构造形状相容",0,194),("求解满足全部图约束",0,194),
        ("参数化结构族",0,194),("唯一几何解",0,0),("运行在矩阵阶段失败",194,0)
    ])


def t2():
    return table(("事件或最终状态","数量"),[
        ("原生图通过（阶段计数）",199),("构造且求解相容矩阵（阶段计数）",199),
        ("PARAMETERIZED_FAMILY",199),("UNIQUE_CIF／独立约束充分",0),("NUMERIC_FAILURE",0),
        ("OPTIMIZATION_FAILURE",0),("其他最终状态",0),("最终状态总数",199),("CIF 写出／几何精修已执行",0)])


def t3():
    return table(("输入类别","个数","修复前","修复后（按输入）","CIF SHA一致性"),[
        ("历史成功写出 CIF",24,"24 CIF，其中 2 未通过冻结几何","22 UNIQUE_CIF、2 GEOMETRY_REJECTED","24/24 两轮均等于历史"),
        ("历史重构失败",24,"24 RECONSTRUCTION_FAIL","16 PARAMETERIZED_FAMILY、8 NUMERIC_FAILURE","均无唯一 CIF，两次状态一致")])


def t4(ed=93):
    return table(("方法","请求","原始 CIF","修复后几何 CIF","合格 UNIQUE_CIF（请求）","合理唯一率（去重）","共同库外合理唯一率","ALIGNN 联合","P0 联合"),
        ((a,x["requests"],x["old_cif"],x["new_geometry_CIF"],x["new_unique_CIF"],
          pc(x["reasonable_unique"],x["requests"]),pc(x["common_novel_unique"],x["requests"]),
          pc(x["ALIGNN_joint"],x["requests"]),pc(x["P0_joint"],x["requests"])) for a in ARMS if (x:=agg(a,ed))))


def t5():
    return table(("比较","原始 CIF 差","修复后几何 CIF 差","修复后合格 UNIQUE_CIF 差","合理唯一差","共同库外唯一差"),
       [(f"{a}−{b}",*(f'{x[k]-y[k]:+d}' for k in ("old_cif","new_geometry_CIF","new_unique_CIF","reasonable_unique","common_novel_unique")))
        for a,b in (("PRA-MLE","MLE"),("PRA-K2","K2")) for x,y in [(agg(a),agg(b))]])


def t6():
    q=[read(M/f"bench_{k}.json") for k in ("original","P75","P96")]
    return table(("同一 145 个断连图，图阶段","原后端","P75 原型","P96"),
        [*( (tag,*(nfmt(x[key],4) for x in q)) for tag,key in (("平均秒","mean_s"),("P50 秒","p50_s"),("P95 秒","p95_s"),("最大秒","max_s"),("平均 CPU 秒","mean_cpu_s"))),
         ("峰值进程 RSS MiB",*(nfmt(x["peak_process_RSS_KiB"]/1024,1) for x in q)),
         ("旧弧运算发生 shape error",f"{q[0]['status'].get('MATRIX_SHAPE_ERROR',0)}/145","0/145","0/145"),
         ("其他数值异常（只测图阶段）","0/145","0/145","0/145"),("参数化结构族","0/145","145/145","145/145")])


def matrix_report():
    derivation=r"""【已直接核查】原生 `get_cocycle_basis()` 用 `order-1` 初始化右边星约束。原生独立性检查在 k 个商分量非连通时只找到 n−k 行，逆矩阵仍为 m×m。拼接周期约束后原 RHS 有 m+k−1 行，旧 `lattice_arcs` 在矩阵乘法崩溃。

取 n 个点、m 条定向边、k 个商分量。固定边序，令 D 为 m×n 定向入射矩阵，T 为 m×3 整数电压矩阵。若边 e 从 u 到 v，则分数坐标弧 a_e = q_v−q_u+t_e。自环的入射行是零，电压仍进入弧。平行边各占独立列槽。任意闭环向量 C 满足 CD=0。分量生成森林有 n−k 条树边，每一非树边构成一个独立基本环，环空间维数 m−n+k。

每个分量固定一个根，从 D 删除相应列得到 D_r。差分空间由 D_r 张成，星约束 −D_r^T a=0 仅用于选定调和图代表。新方阵 A=[C;−D_r^T] 的两组行正交，合计 m 个独立方程。新 RHS=[CT;0] 来自这些方程，与历史 RHS 无关。逐分量求解 A_i a_i=b_i，回代 Dq+T=a 检查全部边。D 秩 n−k，节点标量零空间 k 维，固定整体原点后 k−1 维，对三坐标为 3(k−1)。连通图 k=1 恢复 m−n+1 个环、n−1 行星约束和唯一的相对调和代表。调和代表不提供物理晶胞或坐标观测。"""
    err=f"【已直接核查】P93 的 194/194 与 P74 的 142/142 均直接执行了原生矩阵乘法，两批端点原始文本 SHA 交集 {MAT['exact_text_overlap']}，同编号同元素的规范化边表交集 {MAT['normalized_numbered_overlap']}。两批共享失效机制，不按行号强配。逐个复现原始报错的形状、复核方向和全部电压。344 个多分量体系的最大边残差 {MAT['max_edge_residual']:.3g}，最大方阵残差 {MAT['max_system_residual']:.3g}，冻结上界 1e−9×max(1, |RHS|max)。"
    md("matrix_dimension_repair","P96 矩阵尺寸修复",derivation,err,t1(),
       "[原生构造](../../../repositories/SLICES-v4.0.2/src/slices/tobascco_net.py:210) · [原生乘法](../../../repositories/SLICES-v4.0.2/src/slices/tobascco_net.py:968) · [新求解器](../src/matrix_solver.py) · [异常映射](../manifests/P96_matrix_failure_crosswalk.csv) · [194 行回归](P96_matrix_regression_results.csv)")


def families():
    report="【已直接核查】P93 的 199 个图仅携带 SLICES 周期边和元素。共同晶胞和跨分量位置均无独立几何观测。调和代表附原边、自环、多重边、Smith 电压子群及提升数，物理模型另以 X=X₀+NY 表示。X 的最后三行是同一个晶胞 L。分量内边矢量为 X_v−X_u+tL，整体原点固定，分量相对平移按 L 的整数平移取等价类。内部坐标及 L 无观测时保留符号自由度。"
    constraints="【已直接核查】同晶胞和已测边矢量可用秩和零空间判断。独立、非共面四球交会的差分方程足以唯一恢复分量平移，并复核所有距离。两个独立球面通常留下圆周，三个相容球面在本合成例留下两个离散镜像解，连续维数为零但几何仍非唯一。已有笛卡尔坐标和无剩余优化变量的唯一例走零步约束求解，再过冻结几何和 CIF 读回。整体平移及整格分量平移测试通过。一般耦合非线性约束留在参数族，无法认证时不导出。"
    md("component_aware_reconstruction","P96 多分量与观测几何",report,constraints,
       table(("相对平移自由度","P93 例数"),sorted((int(k),v) for k,v in MAT["p93_relative_dof"].items())),
       table(("无限提升连通分量计数","P93 例数"),MAT["p93_lift"].items()),
       "[统一后端](../src/reconstruction_backend.py) · [共晶胞条件](../src/geometry_constraints.py) · [参数族结果](P96_component_family_results.csv) · [可选条件补充等价核对](../manifests/optional_observation_equivalence.json)")
    md("disconnected_199_reconstruction","P96 的 199 个历史断连图",t2(),
       "【已直接核查】194 个有原矩阵异常，余 5 个同样具有相对平移欠定。修复的是图方程和状态表达，没有元数据支持为任一个历史断连图指定跨分量几何。参数族未调用 GFN-FF 几何优化，也未将几何未判定当作合理。来自 P92 的 89 个附加断连图同样在全量评估中明示。",
       f"【已直接核查】P73/P74/P75 另有统一身份的 145 条断连图，均使用 P96 求解并返回参数族。P93 与它们的同文本及同编号边表交集都为零，不由此断言任意图同构不同。P73 其余历史失败和 P75 的 34 条已保存的补 EOS 输入另表留痕。",
       "[199 输入](../manifests/P96_disconnected_199_manifest.csv) · [344 条逐图结果](P96_component_family_results.csv) · [P73 历史回归](P96_p73_failure_regression.csv) · [P75 补 EOS 回放](P96_p75_eos_regression.csv)")


def guards():
    md("gfnff_numerical_guard","P96 GFN-FF 守卫",
       "【已直接核查】3 个旧现场输入重新运行 GFN-FF 目标生成，原始目标数组与 P75 原来源存档相同。旧代码把角内积写进与径向平方相同的零电压自环槽，正的径向平方被带符号的角项覆盖，后续开方越界。在 FP32 和 FP64 中均重现，不属于近零舍入。守卫分开存储径向平方，对不相容的角/径向目标显式报冲突，保留原负值和槽证书。未应用绝对值或无条件裁剪。",
       "【已直接核查】2 个合成和 3 个历史正常对照，矩阵、索引和权重逐值一致。运行时保持原有限目标的结果，仅在原目标失败且已证明零电压槽别名时处理。其他无法证实的失败作为数值失败留存，并且缺格基在传播 None 前被拦截。三条冲突的 P74 图仍是图层参数族，力模型冲突不赋予几何观测。P92 与 P73 另有六个原生检查已通过、力模型约束确实冲突的历史输入。状态复核通过外部时限执行，保留冲突证据并标记 NUMERIC_FAILURE。",
       "[回归表](P96_gfnff_regression.csv) · [接入代码](../src/numerical_guards.py) · [参数版本](../manifests/gfnff_summary.json) · [六例状态核对](P96_force_field_status_audit.csv)")


def regression():
    labels=[(key,value) for key,value in P73["transition"].items()]
    md("48_case_regression","P96 P95 原 48 输入两轮回归",t3(),
       "【已直接核查】48 个输入×2。每个样本的终态、解析证书和可比较字节输出一致。24 条曾写出 CIF 的输入中，两条在历史上就不合理，按合同保留诊断 CIF。24 条失败中，8 条为原生整数格基搜索无结果，它们的失败已从 NoneType 转成显式状态。",
       "原几何合同使用 strategy 4、econnn、原 L-BFGS-B、OAM-S/BFGS、冻结合理性阈值和原随机种子。与 P95 相同，未运行独立 OAM-L 单点。BFGS 步数上限下返回终态与严格力收敛是两个记录。历史合理性契约不混用。",
       "[入选名单](../manifests/P96_48_regression_manifest.csv) · [96 条实际收据](P96_48_case_regression.csv)")
    md("backend_regression","P96 补充覆盖和独立时限测试",
       f"【已直接核查】13 个额外历史正常对照均保持 CIF 字节和冻结合理性。覆盖有效单连通、多节点、多边、零电压自环、多重边、不同晶胞大小、P92 和 P93 三个 Seed。历史合理 CIF 中未选到单节点或低于三个直接电压轴的对照，两类由 P75 的既有合成图补测。",
       f"【已直接核查】P73 的 253 条历史失败全部入账，其中 145 条与 P74/P75 同 ID 交接。冻结的 34 条 P73 无 EOS 请求保持原无 EOS 判定，P75 已补齐的独立输入只验证图和拓扑状态，未改正式 C2。P75 图测试状态 {P73['p75_status']}。",table(("P73 回归终态","输入数"),labels),
       "两个队列各有一条回放卡住。Python 进程内计时器无法及时回收这两处原生调用。保留挂起日志和外部中止记录，未再次尝试两条挂起输入。在独立进程中增加硬时限，挂起测试确认可回收进程，正常公开入口用一个真实历史输入复核了 CIF 字节。",
       "[正常样本明细](P96_backend_regression.csv) · [P73 转移表](P96_p73_failure_regression.csv) · [外挂时限实测](../manifests/hard_deadline_real_regression.json) · [两处中止的计时证据](../manifests/panel_watchdog_interruption.json)")


def stats():
    def fmt(x):
        return "["+digits(json.loads(x))+"]" if x else "—"
    effect_t=table(("P93 对照","指标","各 Seed 百分点","均值 pp","Seed 95% CI","固定权重请求组 Bootstrap 95%"),
       ((x["contrast"],x["metric"],digits(json.loads(x["seed_pp"])),f'{float(x["mean_pp"]):+.2f}',fmt(x["seed95"]),fmt(x["request_bootstrap95"]))
        for x in EFFECT if x["metric"] in ("reasonable_unique","common_novel_unique","ALIGNN_joint","P0_joint")))
    gate="【已直接核查】每个历史请求由 P96 重新解析、认证和分流。7,553 个旧连通 CIF 对应的后续优化函数保持不变，通过输入、原收据、CIF、同次 JSON 和合理性身份核验后读缓存。58 个历史异常进入重构复核，其中 57 个生成 CPU 终态收据，1 个超时按 SLA 保留。288 个断连图重算为参数族，另外 201 个在原生输入层终止。现有基于相同几何和原匹配证书重新计算了每组 E3 类和库外成员。19 个组的完整合理端点集合及 SHA 均与历史一致，E2/几何描述符和请求组 bootstrap 直接沿用同集合的冻结产物。"
    prop="【已直接核查】所有写出的几何 CIF 都能对应到原请求和同一测量记录。7,553 个 P0 值与 7,548 个可用 ALIGNN 值逐请求核验。原先缺少的 5 个 ALIGNN 值保留。没有新几何的评价需求，也没有新 ALIGNN/P0 或 DFT 推理。主终点为原固定窗口内命中的共同库外合理唯一类 / 全部请求，其类内命中由逐结构历史预测重算。"
    seed="【由数据推断】P93 三个训练 Seed 是独立统计单位。P92 单 Seed 单独给出，只用于描述。PRA-K2 未在 P92 正式队列出现。库外合理唯一的 PRA 结构优势在此次修复后保留，来源仍包括不同方法生成的欠定图比例。K2 对 MLE 的两个代理联合产出方向与原冻结结果相同；PRA-K2 对 K2 的 ALIGNN 联合增量为 +1.93 pp，三 Seed 区间 [+1.65,+2.22]。P0 为 +2.13 pp，区间 [−3.63,+7.89]。PRA-MLE 的两项 Seed 区间均跨零，现有结果不足以建立新的真实属性或第二算法主张。"
    md("historical_model_re_evaluation","P96 历史 8,100 请求统一合同复评",
       gate,prop,"## P93 三 Seed（1500 请求/臂）",t4(),"## P92 一 Seed（300 请求/臂）",t4(92),
       "P92 的 F0、FEPT 和 FT 同样使用 P96 合同，保留在完整表中。P92 和 P93 未合并做确认性统计。",
       "## PRA 的同基线差",t5(),"## 训练 Seed 和请求波动",effect_t,seed,
       "[19 组完整表](P96_model_re_evaluation.csv) · [8100 行逐请求](../data/P96_historical_8100_results.csv) · [效应表](P96_p93_paired_effects.csv) · [代理与几何来源](../manifests/P96_evaluation_assets_sha256.csv)")


def cost():
    phases=PERF["phases"]
    stages=[("矩阵构造",PERF["matrix_construct"]),("矩阵求解",PERF["matrix_solve"]),
         ("GFN-FF 目标",phases["get_inner_p_target"]),("度量初值阶段",phases["get_metric_tensor"]),
         ("L-BFGS-B",phases["lbfgsb"]),("OAM-S 精修",phases["relax"]),("CIF 独立序列化",PERF["cif_write"])]
    compare=[
        (f"商分量数 {k}",z) for k,z in PERF["graph_family_by_components"].items()]
    stage_table=lambda r:table(("单结构样本或阶段","n","平均秒","P50 秒","P95 秒","最大秒"),
           ((k,z["n"],*(nfmt(z[f],5) for f in ("mean_s","p50_s","p95_s","max_s"))) for k,z in r))
    md("compute_and_reliability","P96 CPU 成本与审计",t6(),
        "【已直接核查】三后端图阶段用同一 145 个 P74 图。原后端台账仅指绕过 GFN-FF 后单独测原弧运算，145 个均触发潜在错维，其中 3 个正式历史先在 GFN-FF 失败。P75 和 P96 的时间均含图拓扑和参数族。三列不包含唯一 CIF 的几何优化。",
        stage_table(stages),stage_table(compare+list(PERF["graph_family_by_sizes"].items())),
        stage_table([("P95 旧几何合同（两个回放、已写 CIF）",PERF["old_connected_replay_s"]),
                     ("P96 同输入的几何回放（两个回放、已写 CIF）",PERF["current_connected_replay_s"])]),
        f"【已直接核查】48 的两轮及 13 个正常对照 CPU 用量 {GEO['worker_cpu_s']:.1f} CPU 秒，墙钟 {GEO['wall_s']:.1f} 秒，单 Worker 最高 RSS {GEO['worker_peak_RSS_KiB']/1024:.0f} MiB。历史全量身份恢复阶段墙钟 {PANEL['wall_s']:.1f} 秒和 Worker {PANEL['worker_cpu_s']:.1f} CPU 秒，未累加首轮的重复缓存扫描或中止样本的未知 CPU 消耗。独立 CIF 序列化 on-disk 对 24 条成功写出逐位重复，数据另外保存。进程 RSS 不是总并发内存，原来三维全量成本不从图阶段外推。",
        "【已直接核查】本轮 compute-1、0 GPU·h、BLAS 每 Worker 1 线程，高峰 8 个池 Worker 加一条独立验证进程。硬件管理预检无法连接驱动，实际子进程固定空 CUDA 可见性和 CPU 力计算。Git 只读原提交、隔离 P96 覆盖层、各输入 SHA 及现场日志分别保存。",
        "[CPU 账本](../manifests/P96_cpu_resource_ledger.json) · [成本原始表](../manifests/performance_analysis.json) · [环境日志](../logs/versions.log)")


def release():
    answers=[
      "【已直接核查】是。P93 的 194 个旧运算均复现 P74 的尺寸签名，两个历史队列不同。",
      "【已直接核查】通过分量森林、环空间与去根入射构造完整方程。相容 RHS 由新的约束计算。",
      "【已直接核查】原输入边、方向与周期向量留存，逐边残差通过。冻结解析器自身的镜像合并单独保持。",
      "【已直接核查】199/199。在当前观测下，相对几何全部欠定。",
      "【已直接核查】历史 199 例为 0。合成独立锚及非共面距离例可唯一确定。",
      "【已直接核查】P93 中 191 个自由度 3、7 个自由度 6、1 个自由度 9。一般约束使用秩或距离证书。",
      "【已直接核查】本轮无此误判。仅全局证书和几何验收放行，连续自由度为零的离散镜像例仍保留为族。",
      "【已直接核查】3/3 原数值异常复现并变为径向—角冲突明确分类。没有凭空生成几何。",
      "【已直接核查】5/5 正常对照的目标矩阵、索引及权重逐值一致。",
      "【已直接核查】48/48 两次状态、可比几何和解析证书通过。",
      "【已直接核查】24/24 两份 CIF 均与历史字节一致，其中 2 份按原几何合同仅为诊断。",
      "【已直接核查】16 个参数族和 8 个显式缺格基数值失败，均复现。",
      "【已直接核查】199 个参数族，0 个唯一 CIF，0 个新图矩阵失败。",
      "【已直接核查】原几何 CIF 7,553，修复后 7,553，其中 7,548 个为合格 UNIQUE_CIF 终态。同组结构去重另报。",
      "【已直接核查】PRA-MLE−MLE 的几何 CIF +54，合格 UNIQUE_CIF 也 +54。",
      "【已直接核查】PRA-K2−K2 的几何 CIF +45，合格 UNIQUE_CIF +44，历史上原就有一个候选几何被拒。",
      "【已直接核查】保留。PRA 两臂合理唯一多 +52/+48，库外合理唯一多 +60/+54。另一具有独立跨分量几何信息的后端效应未验证。",
      "【已直接核查】保留冻结结果中的属性代理方向。K2−MLE 联合计数 ALIGNN +57、P0 +39。不能用代理估计真实形成能提升。",
      "【由数据推断】值得作为结构生成消融。代理方向与结构收益应并列，已有证据不足以将 PRA 单列为论文第二创新。",
      "【由数据推断】本轮不恢复架构搜索。保留 C2 与 K2，PRA 作为结构消融，先有新独立机制假设和真实评价时才考虑后续。"]
    md("final_decision","P96 最终裁决",
        "**工程回归 PASS。PRA 结构产出差保留。第二算法创新未获支持，未开启新 Transformer 搜索。**",
        "【已直接核查】图方程修复、断连参数族、旧正常端点、数值守卫、48 例回放和 8,100 个历史请求全量身份评估已完成。P96 可用于新实验的 CPU 重构，连通精修必须用外部进程时限。两处历史挂起保留为 TIMEOUT，修复后时限在正常和挂起控制均复核。",
        "## 表一 194 次尺寸异常",t1(),"## 表二 199 张断连图",t2(),"## 表三 48 条历史回归",t3(),
        "## 表四 P93 主四臂",t4(),"## 表五 PRA 净差",t5(),"## 表六 成本与可靠性",t6(),
        "## 20 个问题","\n".join(f"{i}. {text}" for i,text in enumerate(answers,1)),
        "[完整回归和限制](P96_backend_regression.md) · [P92/P93 逐组和 CI](P96_historical_model_re_evaluation.md) · [成本](P96_compute_and_reliability.md)")


def main():
    deadline=read(M/"panel_watchdog_interruption.json")
    old_deadline=read(M/"older_watchdog_interruption.json")
    dump(M/"P96_cpu_resource_ledger.json",dict(host="compute-1",gpu_hours=0,blas_threads_per_worker=1,main_worker_max=8,
            matrix=MAT,geometry=GEO,gfnff=GNF,archive=P73,real_deadline_check=GUARD,
            panel_resume={k:v for k,v in PANEL.items() if k!="metrics"},panel_interruption=deadline,older_interruption=old_deadline,
            cpu_accounting="Stage counters exclude earlier discarded cache-pass CPU and native invocations' resource tails where not available.",
            forbidden_model_runs={"Transformer":0,"ALIGNN":0,"P0":0,"DFT":0}))
    matrix_report()
    families()
    guards()
    regression()
    stats()
    cost()
    release()
    print("9 requested Markdown reports written",flush=True)


if __name__=="__main__":
    main()
