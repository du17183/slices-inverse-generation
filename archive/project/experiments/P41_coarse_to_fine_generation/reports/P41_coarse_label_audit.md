# P41 周期图标签与 CIF 回环

**PASS。** P26／P27／P40 组身份对齐。Train 1,847、Validation 238，T/V 的组号和 CIF SHA 分别无交集。Test 仅从冻结 P26 清单核对 238 个保护组，不用于统计、拟合或筛选。P27 已认证的训练隔离沿用，P41 没有重新划分。 [组号与 CIF](../data/crystal_group_manifest.csv) · [源哈希](../data/input_sha256.json)

| 检查项 | 结果 |
|---|---:|
| P40 的 N、E、桶、长度与晶系逐结构一致 | 2085/2085 |
| 原生 Strategy 4 不去重与增量事件逐边方向、端点和平移一致 | 2085/2085 |
| 独立 CIF EconNN 重编码 N 与原始 E 精确相同 | 2085/2085 |
| CIF → SLICES → 原生解析的计数回环 | 2085/2085 |
| 随机重排节点/反转边/乱序下的计数不变 | 2085/2085 |
| 含相同周期无向边重复记录的结构 | 0/2085 |
| 含非零平移或其它自环的结构 | 144/2085，共 781 记录，零平移自环 0 |
| 同端点、不同平移的平行周期边 | 1622/2085 结构 |
| 非零平移边 | 55751/85971 原始边记录 |
| primitive fallback 改变 CIF 节点表示数 | 0/2085 |
| 原 CIF 直接重判晶系等于提供的原训练晶系 | 2085/2085 |

P40 的主标签 N 为完成的元素声明数，E_raw 为完成的 (u,v,ΔxΔyΔz) 三元组数。左端点与右端点 Token 到齐也不算边，周期平移标签到齐才提交。D=E_raw/N；N 桶为 ≤6、7–11、12–16、≥17，D 桶为 ≤3、(3,4]、(4,5]、>5。模型用冻结晶系列，重新识别的 CIF 晶系另列。L=H+N+3E_raw，不计 BOS/EOS。 [逐组统计](../data/structural_plan_labels.csv) · [P40 处理](../../P40_condition_hierarchical_generation/src/data40.py#L14-L39)

额外的无向唯一边使用 min[(u,v,t),(v,u,−t)]，区分同一端点对上的不同平移，并将自环 t/−t 视为同一无向记录。原生 fix_duplicate_edge 对 u=v 时保留翻向区别，在这一批中两种唯一边结果无冲突。去重指标不替换主标签。CIF 的 EconNN 与原生 primitive fallback 保留了期望计数，本轮无 N/E/D 不一致需要归因。计数匹配不能证明每个 CIF 与字符串的图节点映射或跨基等价。 [原生计数路径](../../../repositories/SLICES-v4.0.2/src/slices/core.py#L869-L936) · [CIF 审计脚本](../src/label_audit41.py)
