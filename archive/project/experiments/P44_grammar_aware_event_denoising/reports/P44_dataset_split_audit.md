# P44 数据集与泄漏审计

【已直接核查】24,668 条 B 中 21,680 外部训练、1,141 外部验证、1,847 是 A train 重合，不纳入无标签拟合。A 形成能用 P27/P26 准入的 1,847 train、238 val、238 test。隔离的 56 条旧 A train 仅作为历史 C2 参考库的一部分，未参与任何参数更新。Test 不参与采样条件定义、训练、阈值修改、模型选择。A_val 目标附近 32 个 Crystal Group 按条件记录与固定散列建立请求分层，每组四条，固定形成能目标 −1.0 eV/atom；条件晶系使用该组原值。三个模型每种解码的 Request ID、Sampling Seed、批位置完全配对。不使用 Alex。

新 CPU 核对对训练/验证/测试各主要 split 做 Group_ID、CIF_SHA256、Material_ID 及冻结 SLICES 字符串交集检查，未发现交集。P27 的相同输入 SHA 复验，并引用其同约化组成分桶的双向 StructureMatcher 复核，无同构或单向歧义。相同约化组成可跨晶体组分区，P43 以 21,680 完整训练计 173/1,141 的 B_val 有同成分。结论限同来源、按晶体组留出，化学族泛化未核查。

生成端测试匹配独立执行。P30/P26 A 三 split 与 B 外部 train/validation 分开作双向结构匹配，严格阈值 ltol=0.2、stol=0.3、angle_tol=5。匹配 A_test 保留原标签、隔离出可发表的合理唯一与属性统计，同时仍在请求分母。初始权重为无训练快照，排除 P14 曾接触保护结构导致的祖先泄漏。[冻结来源哈希](../data/source_lock.json) [P27 数据与几何交叉检查](../../P27_pretrain_transfer/reports/P27_pretraining_data_audit.md) [P43 成分交集](../../P43_structured_sequence_research/manifests/formula_overlap.json) [128 组请求](../data/evaluation_roster.json)。
