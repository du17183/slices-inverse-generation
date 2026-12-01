# 形成能标签追溯

## 77 个旧材料

【已直接核查】复原了 P76 外部队列的 77 个 MP-20 CIF 和对应的 NIST MP18 结构。77 条 NIST 标签与 ALIGNN 归档测试标签的绝差均 ≤0.002 eV/atom。两档结构按 P65 冻结双向 StructureMatcher **77/77 E3 匹配**，15 个大差值病例全匹配。15 例的原子数逐对相同，单位晶胞体积/原子相对变化的绝值最大约 0.50%。最大形成能差是 mp-1018665 的 −0.32835 eV/atom（MP-20−ALIGNN），对应的体积/原子变化约 0.000018%。这使明显不同的多晶型解释与这些记录不符。

【无法核查】两个旧档均未提供可一一关联的原始任务号、逐任务元素参考、总能、具体修正项或完整离子路径。单个病例的根因保留 UNKNOWN；几何等价不足以区分不同 DFT 设置、参考态、修正或标签修订。15 例逐行包含 ID、差值、结构配对、缺字段和排除状态。整个 77 队列仅用于溯源，均未合并到 D1。

[77 行逐材料记录](../provenance/audited_77_labels.csv) · [15 例差异](../provenance/disputes_15.csv) · [双份结构](../provenance/audited_77_structure_pairs.jsonl.gz)

## D1/D3 同协议标签

【已直接核查】选用 Matbench Discovery 公开 2026-11-19 标签表，同 ID 对应 Wang–Botti–Marques 的已优化 PBE ComputedStructureEntry。附带公共 MP 元素参考。3 个输入均与官方数据注册表 MD5 一致。仅取 PAW-PBE GGA，无 Hubbard U，最终结构 2–20 位点。对每条按 `(CSE 原始总能−元素参考和)/N + 发布的 MP2020 修正/原子` 独立重算。总能对账门为 1e−6 eV，形成能门 1e−4 eV/atom。1,283 条候选中 61 条违反预设 GGA/ID 检查，1,222 条通过数值检查后进入结构暴露审计。最终 465 个去重条目的重算最大差 0.00004663 eV/atom。原始 VASP 任务号未单独发布，保留 UNKNOWN。用已认证的 CSE entry ID、原始行 SHA、最终结构 SHA、赝势名称与元素参考值追到计算档案，不推断未公开的作业参数。

【由数据推断】该集可承担已知暴露范围下的同一发布协议代理验证。旧 MP-20 标签仍独立；没有将不同版本能量拼接，也没有使用模型预测选择真实参考值。

[WBM 作者归档](https://archive.materialscloud.org/record/2021.68) · [Matbench Discovery 数据发布](https://doi.org/10.6084/m9.figshare.22715158) · [新标签及来源清单](../manifests/P76R_formation_energy_labels.csv) · [锁定的取样规则](../manifests/wbm_sampling_lock.md)
