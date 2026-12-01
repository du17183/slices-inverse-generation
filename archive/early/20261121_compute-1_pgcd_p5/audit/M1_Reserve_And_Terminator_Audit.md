# M1-Reserve 与 P2 统一终止器源码审计

【已直接核查】SLICES v4.0.2 源码固定于 `94ef8e079b69c37138159805e3c701b8df87a5d7`，MatterGPT 使用冻结的 183 项词表、415 内容 Token 上限。P0–P4 的冻结清单全部校验通过。[输入身份](source_manifest.json) · [历史 SHA 校验](hash_verification.json)

| 项目 | 源码核查与边界 |
| --- | --- |
| 原子与编号 | 可选空间群/Wyckoff 头来自官方 `get_tokenized_enc` 并按冻结词表组成前缀树。元素连续出现，每个元素词按出现顺序新增一个节点，编号从 0 起。进入边区后原子列表冻结。词表只给出 0–19 索引，已有引用必须小于已知原子数。 |
| 边 | 边为三个 Token `u v δ`。末项是单个三字符方向词，由 `-`、`o`、`+` 表示 −1、0、+1，完整方向词才提交物理边。已读一个/两个字段分别至少还需两个/一个。 |
| 重复与反向边 | P2 共用 B1–B3 使用 `min((u,v,δ),(v,u,−δ))` 做物理边唯一性判定。原生 `check_SLICES` 的重复检查对调不同端点并反转电压。RAPG 继承 P2 自环反向也归为同边的约定。历史原生 M1 还屏蔽零平移自环。 |
| 动态分量 | 历史原生 M1 计算完整商图分量，包括尚未覆盖的孤立点。P2 共用终止只要求每节点被覆盖，允许多分量。RAPG 跟踪分量以计算普通商图循环数，规则允许 $K>1$。 |
| EOS 与上限 | `>` 是训练启动标记。首次 `<` 按统一终止判定，不加一条边，不参与可补边的内容预算。若满 415 内容 Token，则复用同一终止判定，无需补 `<`。序列化重复 `<` 作为 PAD，不计内容或额外候选。空边、两个端点后缺平移、过早 EOS 和越界添加测试见困难样本。 |

源码定位。[冻结词表](../../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/model/eform_bandgap_vocab.json) · [训练 Dataset](../../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/dataset.py#L17) · [官方头部编码 `get_tokenized_enc`](../../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/utils_wyckoff.py#L65) · [P0/P1 `TokenGrammar` 与 B1–B3](../../20261121_compute-1_pgcd_p1/pgcd/src/prefix_graph_state.py) · [P2 共用规则](../../20261121_compute-1_pgcd_p2/src/common_policy.py#L22) · [P5 状态](../rapg/src/prefix_parser.py) · [边界结果](../replay/challenge_cases.json)

## M1 的两个口径

- **历史原生 M1-Reserve**，`ReserveState.allowed` 第 8–40 行。元素阶段加入一个节点时，为 $n$ 条边预留 $3n$ 个 Token，$n$ 是加入前的节点数。边区分别为在途边预留 3/2/1 个 Token，再计算剩余完整边槽 $m=\lfloor(R-c)/3\rfloor$。对拟定边 $i,j$，令 $U'$ 为扣除首次被覆盖端点后的待覆盖节点数，$K$ 为当前分量数，$J$ 表示本边连接不同分量，要求 $m\ge\max(\lceil U'/2\rceil,K-1-J,0)$。EOS 继承 `PrefixState.terminal_ready`，要求边完整、覆盖全节点、单分量和晶格指数 1。 
- **A1 共终止口径**，复用 P2 中只开启 coverage factor 的 M1 消融。下界仅为 $\lceil U/2\rceil$，平移词提交前重算对应完整边。移除连通与格指数要求，终止与 A0/A2/A3 完全共用。否则历史 M1 拒绝一些共终止合法结构，比较会混入端点语义。64 条固定真实序列逐 Token 与 P2 A1 对照通过。另完整复核 2,383 条 P1 原生严格检查，全部还是 `True`。[原生 Reserve](../../../slices_baseline_diagnostic_20261120/p16_20261120/src/reserve_prefix.py#L8) · [原生 EOS](../../../slices_baseline_diagnostic_20261120/p15_20261120/src/experimental/prefix_state_machine.py#L45) · [P2 四臂](../../20261121_compute-1_pgcd_p2/src/common_policy.py#L30) · [复核](../replay/summary.json) · [原生检查复核](../replay/native_revalidation_summary.json)

## 原生严格检查

【已直接核查】Strategy 4 解析失败返回 False。原生构造无向多图，最小生成森林边数为 $V-K$，因而 `graph_rank_check=True` 给出的必要条件是 $b=E-V+K\ge3$。随后它要求每节点出现在边端点，三轴各有非零平移边，执行重复检查，再按轴集合的长度方向选差集，两个差集都非空。最后，Net 的 `simple_cycle_basis`、`get_lattice_basis`、`get_cocycle_basis` 必须未抛异常。源码没有在该路径比较周期电压矩阵秩，也没有检查格指数或执行 SLI2Cry。P5 用 P2 的同一原生入口并隔离其 NumPy 随机状态，设置固定检查种子 2601121，检查结束恢复调用者 RNG。这使本实验可复查，不能据此保证原生内部在任意 RNG 下都确定。[官方检查第 490–559 行](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/core.py#L490) · [Net 内部随机重排](../../../slices_baseline_diagnostic_20261120/upstream/src/slices/tobascco_net.py#L511)

【已直接核查】P1 的训练行 `train:280`（双分量）及 P3 的 413 内容 Token 人工 Si 图（电压秩 0）都通过共用终止及 RAPG 回放。原生 M1 分别在零基位置 113 和 413 拒绝 EOS。P4 记录人工图的 SLI2Cry 没返回 Stage 1，因此该图只认证前缀和终止支持。[双分量原生 M1](../replay/raw_M1_train_280.json) · [秩 0 原生 M1](../replay/raw_M1_P3_R0_413.json) · [P4 归档](../../20261121_compute-1_pgcd_p4/reports/P4_GO_STOP_Decision.md)


【已直接核查】P2 主四臂方案与原生秩无关敏感性版本原先并存。P5 使用后者。158 个原 P2 边界直接重跑 P2 的 `EndpointPolicy(0, native)`，与 P5 结果 158/158 一致。原用例中的 53 个图测试转到共端点后从通过变为不通过（几何夹具 2、对抗夹具 1、随机图 50）。这 53 个原测试均未启用原生检查，差异是端点定义，并非 RAPG 剪枝。详表保留原实验标签和两套判定。[原 P2 的两套口径](../../20261121_compute-1_pgcd_p2/M1_PGCD_Fair_Comparison_Protocol.md) · [逐用例核对](../replay/p2_scope_reconciliation.csv)
