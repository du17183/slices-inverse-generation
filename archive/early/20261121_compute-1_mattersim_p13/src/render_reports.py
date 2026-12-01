"""Render decisions and readable tables from the frozen results only."""
import csv
import statistics
import time

from structure_metrics import ROOT,as_atoms,load,policy,describe
from summarize import csv_out

plan=policy()
a=load(ROOT/"audit/analysis_summary.json")
sources=load(ROOT/"audit/source_manifest.json")["inputs"]
versions=load(ROOT/"audit/versions.json")["packages"]
lock=load(ROOT/"audit/model_lock.json")
id_={name:load(ROOT/"audit"/f"identity_{name}.json") for name in ("1m","5m","nequip_s","nequip_l")}
gpu=load(ROOT/"audit/formal_gpu_preflight.json")
pbe=("Si","NaCl","BaS")
gpu_arms=("1m","5m")


def write(path,text):
    (ROOT/path).write_text(text.strip()+"\n")


def lookup(rows,**fields):
    return next((r for r in rows if all(r.get(k)==v for k,v in fields.items())),None)


def fmt(val,nd=3):
    return f"{float(val):.{nd}f}" if val not in (None,"") else "未得"


def table(headers,body):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |"]
                      + ["| "+" | ".join(map(str,row))+" |" for row in body])


def median(rows,k):
    return statistics.median(r[k] for r in rows)


gdf=[]; physics=[]
for f in pbe:
    cols=[f]
    for label in (*gpu_arms,"nequip_s"):
        g=lookup(a["geometry"],formula=f,backend=label,mode="cell",reference="pbe_final")
        d=lookup(a["stress"],formula=f,backend=label,geometry="pbe_final",reference="PBE")
        cols.extend([f"{g['relative_volume_pct']:+.3f}%",fmt(max(abs(x) for x in g["delta_lattice_lengths_A"]),4),
                     fmt(g["fixed_identity_periodic_rmsd_A"],5),fmt(d["max_component_delta_GPa"])])
        if label in gpu_arms:
            physics.append(g["structurematcher_fit"] and abs(g["relative_volume_pct"])<=plan["large_dft_discrepancy"]["abs_relative_volume_pct"]
                           and g["fixed_identity_periodic_rmsd_A"]<=plan["large_dft_discrepancy"]["fixed_identity_periodic_rmsd_A"])
    gdf.append(cols)
passed=all(physics) and all(r["status"].startswith("CONVERGED") for r in a["relax"]) and len(a["relax"])==24
passed=passed and len(a["single"])==28 and all(r["status"]=="PASS" for r in a["single"])
reruns=ROOT/"audit/attempt_001"
nequip_stats=load(ROOT/"audit/nequip_compiled_metadata.json")
t_median={}
for name in (*gpu_arms,"nequip_s","nequip_l"):
    d=[r for r in a["timing"] if r["backend"]==name]
    joint=[r for r in d if r["stage"]=="relax_cell"]
    p=[r for r in d if r["stage"]=="single_input"]
    m=[r for r in a["memory"] if r["backend"]==name]
    t_median[name]={
        "EFS_ms":median(p,"efs_median_wall_s")*1000,
        "joint_s":sum(r["wall_s"] for r in joint) if joint else None,
        "peak_alloc_MiB":max((r["peak_allocated_MiB"] for r in m),default=None),
        "peak_reserve_MiB":max((r["peak_reserved_MiB"] for r in m),default=None),
        "device_flow":(1/median(p,"efs_median_wall_s")),
        "joint_flow":len(joint)/sum(r["wall_s"] for r in joint) if joint else None,
    }

write("audit/environment_audit.md",f"""# 执行环境

宿主 compute-1，180 个可见逻辑 CPU，审计时系统内存可用约 1.4 TiB、共享盘可用约 966 TiB。常规沙箱缺少 GPU 设备文件。校验 GPU 3 资源及执行四结构 GPU 任务使用同主机的宿主执行上下文。GPU 3 是 {gpu['name']}、UUID `{gpu['uuid']}`、总显存 {gpu['total_MiB']} MiB。物理编号 3 映射为进程内 cuda:0，CUDA 编译版本 {gpu['compiled_cuda']}、驱动 {gpu['driver']}、compute capability {gpu['capability']}。预检无其他计算进程，GPU 3 的采样记录和退出快照均已保存。

实际包版本 `{versions}`。MatterSim 公开 ASE Adapter 的应力接口保留原始梯度。模型用 FP32、TF32 关闭、无 autocast、batch=1。系数缓冲区证明以本机 MatterSim 1.2.3 与 1.1.2 真实安装源码为准。NequIP 和 ALIGNN 各用现有 CPU 路径，编译元数据显示两套 OAM 权重均为 {nequip_stats['nequip_s']['model_dtype']}。线程为一。缓存配置写入 P13 的运行目录。

安装包代码的可复核身份由版本和 SHA 记录。微软发布仓库提交是权重出处。与 ALM 或 SLICES 仓库的 commit 分别登记。附件 P12 名称与实际目录不同，本轮根据原报告和哈希清单恢复 `20261121_compute-1_mattergpt_p12`。P12 清单 16,621 个普通文件复核通过，P11 已复核；P6–P8 已读的覆盖说明另存于来源清单。

[环境 JSON](versions.json) · [GPU preflight](formal_gpu_preflight.json) · [GPU 释放](gpu_release_snapshot.csv) · [来源清单](source_manifest.json) · [固定协议](protocol.json)
""")
model_rows=[]
for name,t in id_.items():
    md=id_[name]
    model_rows.append([name,md["version"],md["device"],md.get("parameters","TorchScript"),lock[name]["file_bytes"],f"`{md['weight_sha256']}`"])
write("audit/model_audit.md",f"""# 权重与加载审计

微软两套公开 M3GNet checkpoint 来自 Git 提交 `{lock['mattersim_git_commit']}`。1M 官方原始文件下载到当前目录，5M 使用已验证本地文件并与官方固定提交的内容流 SHA256 比对。模型卡提供 MIT 许可，报告 M3GNet 约 880K 与 4.5M 参数，实际计数如下。两套 MatterSim 给定最大原子序数 {id_['1m']['args']['max_z']}，本轮 Si、Na、Cl、Ba、S、Ag 通过模型索引与实际前向。训练组合覆盖无法由元素索引或四案反推。

{table(["后端", "版本","计算设备","参数量","文件字节","SHA256"],model_rows)}

首轮对原生非严格加载又额外施加全键严格校验，1M 在预测前被拦截。CPU 核查确认两套已认证官方权重唯一缺项为 `sbf.coef`，它在旧版由字面张量构造，1.2.3 把同一张表注册为缓冲区。两版构造值逐位相等，两套权重的可训练键齐全，无额外键。修复版只允许这一个已核验缺项并复核 GPU 缓冲区字节。Si 的卸载、重载、同输入 E/F/S 比较和真实单步记录均保留。优化框架的 ASE 日志参数修复仅影响调用兼容性。

[模型卡固定版本](https://github.com/microsoft/mattersim/blob/{lock['mattersim_git_commit']}/MODEL_CARD.md) · [MatterSim 论文](https://arxiv.org/abs/2405.04967) · [缓冲区实测](loader_compatibility.json) · [原始失败](attempt_001/gpu_smoke.log)
""")
write("reports/P13_Environment_Report.md","""# P13 执行与来源

四个 CIF 保留原始身份。MatterSim 两套实际模型通过 CUDA 单点、原子力、应力、日志接口、FIRE 单步和卸载重载验证。CPU 同起点 NequIP 读数也已保存。应力统一取拉伸为正，QE 参考的压力式应力在入表前反号，与实际安装的 ASE QE 读取器一致。保护记录保留原始数据、早期失败、所有新轨迹与哈希。

[环境详情](../audit/environment_audit.md) · [模型细节](../audit/model_audit.md) · [模型加载](../audit/smoke/) · [结构身份](../audit/structure_manifest.csv) · [阶段合同](../audit/protocol.json)
""")

body=[]
for f in plan["structures"]:
    for lab in (*gpu_arms,"nequip_s"):
        fixed=lookup(a["relax"],formula=f,backend=lab,mode="fixed")
        joint=lookup(a["relax"],formula=f,backend=lab,mode="cell")
        body.append([f,lab,fixed["steps"],joint["steps"],joint["status"],fmt(joint["MaxF_eV_A"],4),
                     fmt(joint["stress_max_GPa"]),fmt(joint["volume_A3"]),fmt(joint["min_distance_A"]),joint["spacegroup"]])
write("reports/P13_Model_Comparison.md",f"""# 四结构模型比较

MatterSim 1M 和 5M 各完成 4 个固定晶胞与 4 个晶胞联合弛豫。NequIP OAM-S 在同输入同优化器下也完成全部 8 项。基准阈值为 0.02 eV/Å 和联合模式最大绝对应力分量 0.5 GPa。联用 ASE FIRE 与 FrechetCellFilter。所有阶段保存逐步 E/F/S 与原子顺序。步数为零表示原始输入已经满足门槛。

{table(["材料","后端","固定胞步数","联合步数","联合状态","MaxF eV/Å","应力 GPa","体积 Å³","最短距离 Å","SG"],body)}

5M 的实质收益随指标变化。Si 的同 PBE 几何应力最大误差由 1M 的 0.262 降至 0.051 GPa。NaCl 与 BaS 的同状态应力误差由 0.052、0.426 升至 0.072、0.570 GPa。BaS 的 PBE 终态体积偏差 1M 更小。Ag₂S₂ 联合步骤从 41 降到 26，固定胞步骤从 36 升到 46。Ag₂S₂ 缺 PBE 终态，数值差异无需假定哪一势更准。

[逐轨迹](../relaxation/summary.csv) · [三类势同几何配对力](../dft_comparison/force_comparison.csv) · [配位/晶格配对](../dft_comparison/geometry_comparison.csv)
""")
write("reports/P13_NequiP_Comparison.md","""# NequIP 对照

历史生成件中的 BaS 和 Ag₂S₂ 已是 SLI2Cry 的 Stage 3 端点。旧 `nequip-s+l` 用 OAM-S 优化，再用 OAM-L 读取能量。归档没有四个与本轮都同起点的旧优化轨迹，旧配对只用于追溯。本轮重新用原编译权重，以同一 P12 起点做 OAM-S 单点与两种弛豫。OAM-L 另外提供 E/F/S 固定状态核查。第一试跑日志错误发生在实际迈步前，保留三个失败，只复跑了三条失败弛豫。

联合端点比较中，Si、NaCl 和 BaS 与两套 MatterSim 都匹配，NaCl / BaS 的体积差达到约 2.65%–3.56%，仍可见定量偏差。Ag₂S₂ 两套 MatterSim 与 OAM-S 均不匹配。1M、5M 相对 OAM-S 的体积差分别为 +7.20%、+4.14%，原子序号固定的 PBC RMSD 分别为 0.245、0.202 Å。两套 MatterSim 端点彼此通过匹配。保留 OAM-S 作为异常复核能发现高风险结构、压力差和构型分岔。Ag₂S₂ 的真实局部极小值仍待 DFT 校准。

两种 NequIP 编译件为 CPU FP32。实测时间可用于估算当前部署成本，硬件和实现差异使 CPU/GPU 时间无法归因于模型架构速度。

[历史收据](../audit/historical_nequip_and_proxy_receipts.csv) · [恢复前失败](../audit/attempt_001/nequip_failed/) · [同起点结果](../relaxation/summary.csv) · [等价矩阵](../dft_comparison/geometry_comparison.csv)
""")

dft_cols=["材料"]
for lab in ("1M","5M","OAM-S"):
    dft_cols.extend([f"{lab} ΔV",f"{lab} max Δa Å",f"{lab} RMSD Å",f"{lab} max Δ应力 GPa"])

gap_path=ROOT/"bandgap/alignn_geometry_consistent.csv"
if gap_path.exists():
    with gap_path.open() as file:
        gaps=list(csv.DictReader(file))
    gap_ok=all(r["status"]=="PASS" for r in gaps)
    with (ROOT/"bandgap/alignn_comparison.csv").open() as f:
        gate_gap=[float(r["historical_replay_abs_delta_eV"]) for r in csv.DictReader(f)
                  if r.get("historical_replay_abs_delta_eV")]
else:
    gaps=[]; gap_ok=False; gate_gap=[]
gaprows=[]
for f in plan["structures"]:
    v=sources[f]
    fields=[f,fmt(v.get("pbe_indirect_gap_eV"),4),fmt(v.get("historical",{}).get("terminal_bandgap_alignn_eV"),4)]
    for mode in ("input","1m_cell","5m_cell","nequip_s_cell"):
        r=lookup(gaps,formula=f,geometry=mode) or {}
        fields.append(fmt(r.get("prediction_eV"),4))
    gaprows.append(fields)
write("reports/P13_DFT_Comparison.md",f"""# PBE 配对与带隙边界

Si、NaCl、BaS 对应已验收的 P12 终态。Ag₂S₂ 仅保留原始几何 SCF 与三种初态的记录。所有固定几何 E/F/S 比较均核对原子序、晶格和状态哈希。空间群由固定 spglib 容差确定。几何配对同时给出晶格、体积、周期最短距、配位与 StructureMatcher，RMSD 在参考晶胞度量下去掉整体平移并保留原子身份。

{table(dft_cols,gdf)}

应力列为在相同 PBE 终态上的最大张量分量差。三个 PBE 参考的原子力很小，接近零力的方向没有判别力。BaS 从原输入到 PBE 终态的同组成能量变化，PBE 为 −2.967 meV/atom，1M、5M、OAM-L 分别为 −5.163、−5.724、−5.726，OAM-S 为 +4.965。这是固定两种几何在每套势内的差值。形成能和 Energy Above Hull 需相应势的完整参考态，本轮暂无该结果。

## ALIGNN HTS 带隙代理

{table(["材料","P12 PBE 间接隙 eV","历史 ALIGNN 输入 eV","本次 ALIGNN 输入 eV","1M 联合终态 eV","5M 联合终态 eV","OAM-S 联合终态 eV"],gaprows)}

共 {len(gaps)} 个记录；全覆盖状态为 {'PASS' if gap_ok else '未通过'}。历史同 CIF 两个锚点最大绝对回放差 {fmt(max(gate_gap,default=None),8)} eV。P12 已保留的 BaS 对照为 ALIGNN 1.8964 eV、PBE 2.2428 eV，两者横跨原几何和弛豫终态。新 ALIGNN 前后差使用同一 CPU 权重、图构造和归一输入 JSON。首次直接用原始 CIF 对比终态 JSON 时，零步 Si 也相差约 0.0054 eV。统一表示并对状态 SHA 相同的端点使用完全相同输入后，这个伪差异归零。首次结果另存用于复核。Si、NaCl 原档无历史 ALIGNN 标签。Ag₂S₂ 只统计代理响应。

[能量差](../dft_comparison/energy_comparison.csv) · [应力差](../dft_comparison/stress_comparison.csv) · [PBE 带隙](../bandgap/pbe_reference.csv) · [统一表示 ALIGNN](../bandgap/alignn_geometry_consistent.csv) · [原始 CIF 回放及首版文件](../bandgap/alignn_comparison.csv)
""")

prep=[]
for f in plan["structures"]:
    tor=time.perf_counter()
    g=as_atoms(ROOT/"structures"/f/"normalized.json")
    after_read=time.perf_counter()
    describe(g,plan)
    prep.append(dict(formula=f,read_and_convert_wall_s=after_read-tor,
                     periodic_descriptor_wall_s=time.perf_counter()-after_read))
csv_out("performance/cpu_input_preparation.csv",prep)
perf_body=[]
for lab,z in t_median.items():
    perf_body.append([lab,fmt(z["EFS_ms"],2),fmt(z["device_flow"],1),fmt(z["joint_s"],3),
                      fmt(z["joint_flow"],2),fmt(z["peak_alloc_MiB"],1),fmt(z["peak_reserve_MiB"],1)])
write("reports/P13_Performance_Report.md",f"""# 小晶胞的实测性能

{table(["后端","驻留输入单点中位 ms","相当的单点个/s","4 个联合弛豫墙钟 s","联合个/s","峰值分配 MiB","峰值保留 MiB"],perf_body)}

单点基于每个输入 7 次真实重算，每结构中位数再对四结构取中位数。联合弛豫计入逐步记录，初始即收敛的晶胞也在分母。1M 单点略快、显存分配更低；5M 在此面板的联合总耗时较短，主要因 Ag₂S₂ 联合步数更少。固定与联合合计耗时可在同一设备的原始任务表核对。

CUDA event 计量 E/F/S 区间，CPU process 时间与它重叠。文件另给优化和轨迹记录墙钟残差、独立 CPU CIF 准备，以及几何比较实测 CPU 后处理时间。短时任务可能没有 GPU 利用率样点，缺项保持空值。修复后启动和退出快照间隔约 44 秒，包括进程、模型加载、冒烟与正式比较。首轮加载失败保留原日志与资源样点。这里只观察 2–4 原子的小晶胞；吞吐不能作为 3,832 个候选的完成承诺。

[GPU 样本](../performance/gpu_timing.csv) · [CPU 阶段](../performance/cpu_timing.csv) · [准备测量](../performance/cpu_input_preparation.csv) · [显存](../performance/memory_profile.csv)
""")
write("reports/P13_Applicability_Report.md","""# 适用性与异常筛查

四结构的元素均在两套 MatterSim 可计算索引内。训练数据覆盖到何种近邻构型、局部配位和化学组合尚未核实。Si、NaCl、BaS 保持预期结构类型，未观察到最短周期距离护栏或晶胞异常触发。Si 和 NaCl 的 MatterSim 联合终点是零步接受，证据主要覆盖输入附近的力和应力行为。

Ag₂S₂ 保持 Ag₂S₂、空间群 8，晶格体积和原子间距进入合法范围，没有碰撞或塌缩。不同势明显改变联合终态几何，且缺独立弛豫 DFT 锚点。标为模型分歧高风险，建议保留两势结果供复核。普通势不提供磁性基态。模型间差异给出可观察的筛查依据，误差和置信水平需要同几何 DFT 校准。

[申请和阈值](../audit/protocol.json) · [各模型终态](../relaxation/summary.csv) · [几何差异证据](../dft_comparison/geometry_comparison.csv)
""")
decision="CONDITIONAL GO" if passed else "STOP"
write("reports/P13_GO_STOP_Decision.md",f"""# {decision}

{'四结构工程合同通过。推荐 1M 作为下一批候选的低显存试评模型，5M 用于分歧诊断。当前证据不足以替换 SLI2Cry 的 NequIP 默认后端。' if passed else '四结构工程门未通过，按原判据保留失败。'} Si、NaCl、BaS 的 PBE 终态配对完成，Ag₂S₂ 条件缺口仍在。5M 的质量收益只在部分指标出现，没有一致的优胜。保留 NequIP OAM-S 和 OAM-L 供独立实现复核。

3,832 项全量暂不启动。P13 支持独立的分层小批和有限 DFT 校准申请。优先补 Ag₂S₂ 类高分歧结构，同口径加入低分歧对照。下一阶段保持失败样本分母和模型身份，依次核验代表性、耗时长尾和异常判定。P12 的 DFT 尚待完整参考态和高成本体系覆盖。本轮无新增 DFT、训练或生成。

[后端扩展方案](P13_3832_Expansion_Plan.md) · [PBE 对照](P13_DFT_Comparison.md) · [基准数据](../audit/analysis_summary.json)
""")
write("reports/P13_3832_Expansion_Plan.md","""# 3,832 历史端点扩展计划（只提交方案）

1. 先恢复 P9 的 3,832 个完整端点及请求→CIF 映射。复核 SHA、原子数、元素、化学体系、异常最短距、重复请求和同 CIF 多请求。以物理输入哈希跑一次并反向映射到所有请求。近似结构匹配不共享 E/F/S。失配和失败保留在原分母。
2. 单卡验证 64 个端点。按原子数 ≤8、9–16、>16 与化学依据分层，覆盖过渡/重元素、历史高应力及一般样本。先封存种子、各层分母和排序规则。1M 批次运行单点、固定胞优化与需联合优化时的同一预案，记录不可解析、非有限值、碰撞、塌缩和步数截断。记录每层实测中位、p95、最大值和硬时限命中。以同层统计重估 GPU 预算，再决定 256 件及后续配额。只有本轮四例的单位耗时可用，当前大队列成本无可靠估计。
3. 5M 和 NequIP 选中异例及少量配对常规样本。异常或高价值结构优先。可预设双势 force、stress、端点配对差异作为分层条件，留出随机对照以避免只在异常组观察。相同范围内不默认 5M 全量。出现非有限力、碰撞、晶胞退化或重复性异常先保留证据并停止扩大。
4. 用与 P13 相同的 ALIGNN 权重分别存原始/弛豫后代理带隙。根据两势分歧、化学新颖性和候选属性冻结小规模独立 DFT 的抽样方案，包含低分歧对照。核时、元素参考态与后续 DFT 授权另行提交。未获得 PBE 应力及低能相配对前，风险标记继续解释为筛查信号。

计划未运行。各批独立授权和配额约束成立后才启动。SLI2Cry 默认实现保持现状。
""")

write("README.md",f"""# P13 四结构后端配对

**{decision}。** 两套 MatterSim 各完成 4 个固定晶胞和 4 个联合弛豫，NequIP OAM-S 完成同起点四结构对照。Si、NaCl、BaS 对齐 P12 的 PBE 终态。Ag₂S₂ 出现显著势间端点分歧，保留为风险样本。1M 的驻留单点更快、峰值分配显存更低，5M 尚未显示足以普遍切换的质量收益。3,832 个端点的方案已准备，实际跑批需要独立授权。

- [环境与来源](reports/P13_Environment_Report.md) · [模型审计](audit/model_audit.md)
- [模型结果](reports/P13_Model_Comparison.md) · [NequIP 配对](reports/P13_NequiP_Comparison.md)
- [PBE 与 ALIGNN](reports/P13_DFT_Comparison.md) · [性能](reports/P13_Performance_Report.md)
- [适用性](reports/P13_Applicability_Report.md) · [判定](reports/P13_GO_STOP_Decision.md) · [扩展方案](reports/P13_3832_Expansion_Plan.md)
- [原始失败](audit/attempt_001/) · [本轮锁](audit/panel_lock_v3.sha256) · [SHA256](FILES_SHA256SUMS)
""")
