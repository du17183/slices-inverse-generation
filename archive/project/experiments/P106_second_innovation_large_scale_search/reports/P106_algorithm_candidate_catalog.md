# P106 算法候选目录

| 编号 | 候选 | 家族 | 原文 | 瓶颈 | 与 C2 的关系 | 预期及风险 |
|---|---|---|---|---|---|---|
| C01 | 终点审查下的序列风险界 | SEQ | https://arxiv.org/abs/1512.02433;https://arxiv.org/abs/1612.00563 | P96 参数化族和 P32/P34 的高噪声风险 | 在 C2 合法支持内训练 | 可用 CIF 增多的假设；区间上界优化会使未知等价于最坏，可能只是偏好易重构 |
| C02 | 批量库外唯一覆盖的边际效用训练 | SEQ | https://arxiv.org/abs/1511.06732;https://arxiv.org/abs/2111.09388 | P77 库外下降，P72 固定预算图覆盖 | 固定同一 C2 支持，奖励依其他请求 | 希望降低组内重复；P104 合理端点只少 1 条说明明显余量不足；可能削弱属性 |
| C03 | 同组成跨控制目标的一致性偏好 | PREF | https://arxiv.org/abs/2305.18290;https://arxiv.org/abs/2310.12036 | P97 条件响应与代理分歧；P42 同组成差异 | C2 与训练偏好正交 | 假设改善联合窗；可能选择共同代理偏差、牺牲多样性 |
| C04 | 带显式结构护栏的单例 KTO | PREF | https://arxiv.org/abs/2402.01306;https://arxiv.org/abs/2405.14734 | P76R 标签准入及 P96 status，P77 退化 | 与 mask 独立但重合大于预期 | 可能强化已知可重构类型，生成收益推测 |
| C05 | 完成行压缩与确定性请求提交的 C2 推理 | SEARCH | https://arxiv.org/abs/2309.06180;https://arxiv.org/abs/2211.17192 | P16 吞吐护栏；P104 冻结批形式核查 | 保持 C2 mask、top-k/top-p、拷贝语义 | 能提高每分钟产出且请求级分布不变是假设；端到端提升受 P96 限制 |
| C06 | 抗共享前缀相关性的两层候选预算 | SEARCH | https://arxiv.org/abs/1610.02424;https://arxiv.org/abs/2408.03314 | P39/P58 共享分支结果不稳定，P72 覆盖 | C2 内分支，所有候选口径一样 | 可能提升等费覆盖；池相关过高和构象不确定约束收益 |
| C07 | P96 证书级联的三态核验与保序预算 | VERIFY | https://arxiv.org/abs/2104.05218;https://arxiv.org/abs/2305.20050;https://arxiv.org/abs/1301.1493 | P96 稳健后端、迟到重构、参数族单列 | 不更改 C2 与生成输出 | 目标总有效唯一每墙钟更高；单一 CIF 语义必须不变 |
| C08 | 双代理分歧时弃权的排序 | VERIFY | https://arxiv.org/abs/2110.14168;https://arxiv.org/abs/2210.15097 | P97 双评价分歧 | C2 同抽样 | 或改善保守打分；可能偏向中间与已知化学区域 |
| C09 | 同目标干预对照下的组成分层序列倾斜 | COND | https://arxiv.org/abs/2306.17806;https://arxiv.org/abs/1810.04650 | P97 响应但联合收益不足；P40/42条件性 | 不更改 C2 支持 | 可能真实提高形成能/带隙控制；组成/几何可辨识性仍低 |
| C10 | 双任务梯度约束的可控运动 | COND | https://arxiv.org/abs/2001.06782;https://arxiv.org/abs/2202.01017 | P48 梯度冲突，P97目标异质 | 损失互补，解码固定 | 可能减少结构/条件权衡；可能只提高教师强制 |
| C11 | 按结构覆盖分层的前缀漂移信赖域 | OPT | https://arxiv.org/abs/2010.01412;https://arxiv.org/abs/1612.00796 | P77 早期库外损失，P78 普通早停 | C2 只定义共同支持 | 在保留几何库外率时改善代理；教师前缀 KL 与自由生成漂移不总关联 |
| C12 | 等训练预算的轨迹权重平均对照 | OPT | https://arxiv.org/abs/1803.05407;https://arxiv.org/abs/2203.05482 | P77/P78 显示早期小步的区别 | 相同 C2 | 可能回收晚期崩缩；不验证独立算法 |
| C13 | 可逆周期拓扑事件分块生成 | LATENT | https://arxiv.org/abs/2305.07185;https://arxiv.org/abs/1711.00937 | P43/P44 事件表示，P75 多分量 | C2 作为约束接收，不改语义 | 可能减短路径有效长度，过度依赖计划可损害多样性 |
| C14 | 潜码拓扑与几何多解的条件分离 | LATENT | https://arxiv.org/abs/2110.06197;https://arxiv.org/abs/2203.01941 | P102 多自由度，不可识别 | C2 只生成图 | 真实几何多样性的研究假设；改变问题且需要新监督 |
| C15 | 标准选择性状态空间对照 | ARCH | https://arxiv.org/abs/2312.00752;https://arxiv.org/abs/2405.21060 | P85–92 与 P57，短序列 CPU 瓶颈 | 相同 C2 状态 | 可能提高吞吐，尚无正确引用/OOD 收益证据 |
| C16 | 带结构引用可检验性的分层递归计算 | ARCH | https://arxiv.org/abs/1807.03819;https://arxiv.org/abs/2404.02258 | P58/P90 MoD，P98融合效应小 | C2 不变 | 可能缩短平均推理；未测延迟 |
| C17 | 可认证的终止可达性计数 | STRUCT | https://arxiv.org/abs/2109.05093;https://arxiv.org/abs/1704.07138 | P73 34 条特定窗口不可达，P5/P30 | 若仅遮挡非法扩展等价于 C2/FFAD；质量无新阶段 | 最多上界来自 P73 小窗口，不能推为现实 |
| C18 | 用不变量证书区分确定失败与几何未知 | STRUCT | https://arxiv.org/abs/1703.00443;https://arxiv.org/abs/1301.1493 | P96/P102 拓扑不等于几何 | 不作为 C2 mask；可保留为法证检查 | 可解释失败，真实新增产出没有合适假设 |
| C19 | 匹配曝光量的分组稳健梯度采样 | DATA | https://arxiv.org/abs/1803.00942;https://arxiv.org/abs/2305.10429 | P81 单 seed规模收益、P82 跨 seed 不确定；P25/P22 | C2 留出验证 | 希望降低稀有组风险；若重要性校正无偏目标通常只能推梯度方差改善 |
| C20 | 结构等价组分折下的定向补集选择 | DATA | https://arxiv.org/abs/2107.06499;https://arxiv.org/abs/2302.03169 | P65 泄漏和可信代理；P104 split 清晰，P82 尺度复验 | 固定 C2 | 或增加库外覆盖；可能丢弃高价值稀有图 |
| C21 | 显式区分全路径合法性条件分布和逐步掩码 | STRUCT | https://arxiv.org/abs/2405.21047v4;https://arxiv.org/abs/2305.13971 | P73 仍有窗口不可达，P104 C2 后剩余主要 P96/属性 | C2可作共同支持，完整概率重权影响采样分布 | 理论避免偏向低完成概率的分支；暂无证据会改善可用唯一或属性 |

## C01 终点审查下的序列风险界

- **objective** 最小化 max_{r_i∈[l_i,u_i]} E_π[1−r_i]；UNKNOWN 的区间 [0,1] 单列
- **mechanism** 以冻结 C2 rollout 取得 P96 三态，按候选风险重权，用冻结同条件参考作方差控制；参数化族保留
- **with_K2** 与并行未来 token 无关；K2 能共用
- **with_PRA** 无指针修改
- **implementation** 序列级损失，需要 rollout 和独立几何合同
- **training_and_checkpoint** 微调；可复用 MLE/K2
- **required_data** P104/P96 全分母；参数族缺真实可实现端点标签
- **planning_cost** 3e6 Token/臂再加候选生成/P96；需几何标签
- **minimum_test** 用档案做上下界符号敏感性，观察有无改变方法排序
- **stop_condition** 合法未知换编码后方向翻转或收益仅来自易重构类即停
- **prior_work** P32 风险训练、P34 奖励，三态不是已经发表/已实现的方法

## C02 批量库外唯一覆盖的边际效用训练

- **objective** J=E[Σ_g w_g 1{有 g 的合格请求}]；边际奖励 Σ_g w_gΔ1_g
- **mechanism** 按块 P96/E3 和共同库归类；留一边际增量作为 score-function 回报
- **with_K2** K2 作为强监督初始化
- **with_PRA** PRA 不影响结构判定
- **implementation** 训练 objective 加批内分组奖励
- **training_and_checkpoint** 需要微调，复用现有主干
- **required_data** 需多个可信出样且每块完整匹配、分组稳定
- **planning_cost** 每组 m 次生成/重构；代价至少呈 m 倍于单轨迹标签核算
- **minimum_test** 先用不同区间/代理的档案做耦合块敏感性；预先分离组内重复和跨参考库匹配
- **stop_condition** 理论可回收重复产出 <5% 或新颖增量在诸种子方向不稳即停
- **prior_work** P31/P32 与 set-submodular/RL；新增批效用目标，真实标签尚需冻结

## C03 同组成跨控制目标的一致性偏好

- **objective** −w logσ(β[(logπ/π₀)_+−(logπ/π₀)_−])
- **mechanism** 匹配目标/组成/规模；两个代理方向一致且差值大于成组不确定度才赋偏好，否则弃权
- **with_K2** K2 同点初始化和等 Token
- **with_PRA** PRA 不加节点头
- **implementation** 偏好损失、配对器
- **training_and_checkpoint** 需微调；现权重可用
- **required_data** 需同组成、跨结构、有可信成组形成能真值，目前不足
- **planning_cost** ~3e6 Token/臂加两个端点评价；独立标注成本未知
- **minimum_test** 盲化训练/测试结构 ID 后测双代理一致性与独立 DFT 标签覆盖
- **stop_condition** 独立样本无法可靠覆盖或相对配对随机不超过 0.6 即停
- **prior_work** P31 DPO；参考 DPO / P42 组成配对，属适配

## C04 带显式结构护栏的单例 KTO

- **objective** 以单例效用相对 KL 点分类；长度仅作分层
- **mechanism** 可认证非法作为负例，已确认可用且库外的作为正例，其余弃权
- **with_K2** K2 等曝光对照
- **with_PRA** 无指针
- **implementation** 单例微调损失
- **training_and_checkpoint** 复用 MLE
- **required_data** 不同条件、规模下可靠标签
- **planning_cost** ~3e6 Token/臂；需样本重加权
- **minimum_test** 先打乱目标与结构标签作反证；对比长度/组成规则基线
- **stop_condition** 若 300 个以上可信标签不可用或仅同 C0 下有效即停
- **prior_work** KTO 直接迁移；P34/P31、P77

## C05 完成行压缩与确定性请求提交的 C2 推理

- **objective** 保持 qθ(w ∣ h,C2)，最小化完整请求组的真实耗时
- **mechanism** 只推进未完行，KV 与状态按 Request ID 移转；按原逻辑序号提交，分配独立反事实 RNG 合同，固定端到端核时
- **with_K2** 复用相同 K2 checkpoint
- **with_PRA** 复用同 PRA/冻结 MLE权重
- **implementation** 仅推理调度，无训练
- **training_and_checkpoint** 复用所有已认证权重
- **required_data** 冻结原始批 tape、同分布新独立请求
- **planning_cost** CPU 回放与历史块；如将来批准 0.3–1.0 GPU·h 且 CPU 重构需计单独账
- **minimum_test** 离线读真实 EOS，检验有效行单调压缩和已保存相同分布样本；对比现代 KV 同类实现
- **stop_condition** 若已有真实 KV 活跃压缩或固定墙钟改善<10%，或改变 mask/RNG contract 即停
- **prior_work** PagedAttention/Orca 类既有；P33 精确投机和 P58 改候选算力分配均不同

## C06 抗共享前缀相关性的两层候选预算

- **objective** E[unique(P96 valid) ∣ 等时]；用成对 E3 碰撞率估算分支边际效用
- **mechanism** 先冻结独立根占比，再给每根限定扩展，重构提交与唯一判定单列
- **with_K2** 复用 K2
- **with_PRA** 不使用裸指针作前缀打分
- **implementation** 搜索策略，无训练
- **training_and_checkpoint** 复用同一权重
- **required_data** 需要同父前缀有可重复 RNG 干预与等预算独立根
- **planning_cost** Pilot 96/臂 0.25–0.8 GPU·h规划；增重构
- **minimum_test** 盲化比较独立重抽、固定同根、大组合的成对方差；现有 paired sibling 证据不足
- **stop_condition** 不同成本口径方向反转，或对强独立重抽下界≤0即停
- **prior_work** P39/P58及 beam 多样性，近重复

## C07 P96 证书级联的三态核验与保序预算

- **objective** 先运行确定性证书 c(x)，P96 终态映射必须与全流程一致；UNCERTAIN 原样进入后端
- **mechanism** 精确输入和整个配置身份缓存；编排仅在证书蕴含原失败回执时省工；图等价不共享几何
- **with_K2** 可跨同 K2 验证
- **with_PRA** 可跨 PRA，后端一致
- **implementation** 只包装 P96 CPU
- **training_and_checkpoint** 不训练，可复用所有权重
- **required_data** 需保留输入、运行状态、阶段计时、失败类别
- **planning_cost** CPU 原档重播；未来 GPU 同请求捕获可选 0–0.3h；CPU成本须实测
- **minimum_test** 独立档案按完整 SHA 比较排队/停止的证明域和成本，拆除 exact same-key 空收益
- **stop_condition** 任何 UNKNOWN 被错判、无净节省或节省只来自已执行的守卫即停
- **prior_work** P10 等价缓存、P58 后端排序、P95/96；通用级联机制先例

## C08 双代理分歧时弃权的排序

- **objective** r=两个代理命中集合交集；分歧作为 abstain
- **mechanism** 先取 P96 合理库外，代理只决定合格候选调度，不改变 token 分布
- **with_K2** 兼容
- **with_PRA** 兼容
- **implementation** 后处理，不训练
- **training_and_checkpoint** 复用
- **required_data** 需要同分布外部真值才能声称条件有效
- **planning_cost** 每候选两个代理；本轮0
- **minimum_test** 按 P97 子组做留出校准与覆盖曲线
- **stop_condition** 首个观察只有同源代理改善或覆盖过低即停
- **prior_work** P09/P28/P65 及 verifier 直接迁移

## C09 同目标干预对照下的组成分层序列倾斜

- **objective** min_π KL(π ∥ π₀) s.t. E[φ_g ∣ do(c),z] 分层约束
- **mechanism** 冻结 composition Stratum 和独立标签，正反目标对同前缀概率做有限干预；权重需训练面板估计
- **with_K2** 同一 K2
- **with_PRA** 与 PRA 端点独立
- **implementation** 小幅训练倾斜分数或附加重加权
- **training_and_checkpoint** 可复用现有权重
- **required_data** 同组成多结构需外部形成能和带隙；缺口明确
- **planning_cost** 每步可能额外条件评分或 2–4 个条件分支
- **minimum_test** 先只估计同组成标签覆盖并验证冻结历史条件置换
- **stop_condition** 组成基线能解释全部或 DFT 同口径不存在即停
- **prior_work** CFG/P29、P97、P42；组成分层可作为实验设计

## C10 双任务梯度约束的可控运动

- **objective** 最小化训练结构损失且 g_attr·δ≥0，分别监测形成能/带隙
- **mechanism** 仅标注梯度方向有跨折一致性时投影；Pareto 折中不由代理评估决定
- **with_K2** 以 K2 辅项作独立对照
- **with_PRA** 无指针改动
- **implementation** 训练多损失与额外 backward
- **training_and_checkpoint** 复用
- **required_data** 可靠双目标标签和探针
- **planning_cost** 每步 2–3 任务梯度，CUDA 预算对照必要
- **minimum_test** 先验证冻结已存梯度能否指向成组外部标签
- **stop_condition** 无稳定冲突或相同时间 MLE/K2 更优即停
- **prior_work** PCGrad/MGDA直接先例；P48/P76

## C11 按结构覆盖分层的前缀漂移信赖域

- **objective** min L新 s.t. max_s E_{h∼π₀,s} KL(q₀ ∥ qθ)≤ε_s
- **mechanism** 用固定早停前的独立非测试前缀、固定 C2；用多组 KL 乘子限制尾部；比较相同强度单一 KL
- **with_K2** K2/标准 MLE 同基线
- **with_PRA** 与指针无关
- **implementation** 训练增加参考 logits 和条件 group 对偶
- **training_and_checkpoint** 微调可复用
- **required_data** 缺跨 step 合同的完整 rollout logits；有数据 ID 和标签
- **planning_cost** 1–3× 原训练，参考 cache 估算见预算
- **minimum_test** 离线盲查解释 P77/P78，各长度和组成的有无选择性漂移
- **stop_condition** 在保留先行小组中无预测力、相对早停不足 3pp 或库外退化>2pp 即停
- **prior_work** P64 DPFT/PCF、EWC/KL trust region；保守视为近重复

## C12 等训练预算的轨迹权重平均对照

- **objective** θ_out=Σ w_j θ_j，在开发留出冻结时间窗
- **mechanism** 早停、末步和预先平均对照；严禁正式集选权重
- **with_K2** K2 同类平均，头纪元一致
- **with_PRA** 适用同拓扑
- **implementation** 同架构权重算术，不需训练
- **training_and_checkpoint** 复用同一个优化 run checkpoint
- **required_data** 已存多个相邻 checkpoint 与 dev ID
- **planning_cost** CPU平均；未来固定生成 0.2–0.6h规划
- **minimum_test** 预先检查权重字典与未存点、线性插值的来源
- **stop_condition** 无固定适配假设或与精调早停持平即停
- **prior_work** SWA/Model Soups 直接迁移

## C13 可逆周期拓扑事件分块生成

- **objective** p(e)=p(plan)∏p(e_j ∣ e_<j,plan)，固定可逆拼接
- **mechanism** 计划仅含原子数量和分量预算，事件模型逐块发完整三元组；由 C2 守卫
- **with_K2** K2 作为等 Token 预算基线
- **with_PRA** 无查询扩展
- **implementation** 事件 tokenizer/输出头与规划器
- **training_and_checkpoint** 需重训/新增主干
- **required_data** D20000 加独立 E2 身份；无需 DFT 但性质不能声称
- **planning_cost** 约 3e6–1.5e7 Token/臂；实际显存待测
- **minimum_test** 穷举小图、D20000 只解析做双向还原比例和 token 分布
- **stop_condition** 无严格可逆性或事件机制已等价于 P43/P35 即停
- **prior_work** P41/P43/P35 与 MEGABYTE、VQ

## C14 潜码拓扑与几何多解的条件分离

- **objective** p(graph ∣ c)p(z_g ∣ graph,c)p(crystal ∣ z_g,graph,c)
- **mechanism** 比对独立几何监督的同 E2 多 E3 样本，观测不足时保持参数族
- **with_K2** 需要另练几何结构
- **with_PRA** 无指针
- **implementation** 新编码器、先验和几何解码
- **training_and_checkpoint** 完整训练
- **required_data** 同图多几何独立数据不存在认证覆盖
- **planning_cost** 至少多阶段；无法从当前账本精确换算
- **minimum_test** 先对已归档的确定 E2/E3 扫同图多解身份
- **stop_condition** 缺独立 E3 条件监督，回到明确欠定任务
- **prior_work** P41/P68/P102及CDVAE

## C15 标准选择性状态空间对照

- **objective** 输入依赖隐状态更新 h_t=A(x_t)h_{t−1}+B(x_t)x_t
- **mechanism** 在相同 415 面板仅量化估算内存、静态计算；如做须和高效 Transformer 比
- **with_K2** 新主干需等曝光 K2 对照
- **with_PRA** 不用 PRA 记忆
- **implementation** 替换 backbone
- **training_and_checkpoint** 需要重训
- **required_data** D20000；可能拿不到稳定 fused kernel
- **planning_cost** 标准全训练；CPU/GPU阶段总成本高于只调度方案
- **minimum_test** 测 415 阶段实际 KV 显存速度占比上限；仅档案
- **stop_condition** GPU收益不足使端到端减少≥10%或无确切结构收益假设即停
- **prior_work** Mamba 直接迁移，P56/P57及P90

## C16 带结构引用可检验性的分层递归计算

- **objective** min L+λ E[计算]；在满足检查点正确引用概率下分配共享 block 深度
- **mechanism** 训练因果路由，仅按当前前缀可见类型与计算余量；不加入新慢模型
- **with_K2** 等参数和 FLOPs 的 K2
- **with_PRA** 不新增 pointer
- **implementation** 递归计算及路由
- **training_and_checkpoint** 需训练；主干可能初始化
- **required_data** D20000 +可靠在线停算统计
- **planning_cost** 训练深度增加与 GPU 分支开销
- **minimum_test** 静态比较 role 与超阈实际负载，禁止看结果选 role
- **stop_condition** 无耗时/引用相关或 routing 与已完成 MoD 等价即停
- **prior_work** Mixture-of-Depths/P90 与 P58

## C17 可认证的终止可达性计数

- **objective** 在剩余预算 b 对闭合自动机计可行后缀 h(s,b)，计算可行性与支持
- **mechanism** 只在缩小语法子域做精确 DP；完整历史真实集安全回放
- **with_K2** 可复用
- **with_PRA** 无指针
- **implementation** 推理合法性
- **training_and_checkpoint** 不训练
- **required_data** C2 权重与真实合法序列
- **planning_cost** DP 可能指数；无法用 34 条替代端点增量
- **minimum_test** 用小空间枚举验证等同，以及 P73 的损失上界
- **stop_condition** 任何合法序列误剪或可回收率上界<3pp即停
- **prior_work** PICARD、PGCD/P73；主要是强约束变体

## C18 用不变量证书区分确定失败与几何未知

- **objective** 精确图不变量仅判明已定义终态的不可满足 witness
- **mechanism** 返回 UNKNOWN 无偏认，保持参数族；与 C2 秩/覆盖检查作用域分离
- **with_K2** 兼容
- **with_PRA** 兼容
- **implementation** 后端离线符号判别
- **training_and_checkpoint** 无需训练，直接读证据
- **required_data** 需要已定义闭合后失败合同，不能把几何未知作负类
- **planning_cost** CPU 数学验证，未来0新增直接 GPU
- **minimum_test** 先举两个同图不同几何的反例验证触发区域
- **stop_condition** 任何使用拓扑推断几何或与 P96 证书完全一致即停
- **prior_work** P10/P95/P96/P102，主要诊断

## C19 匹配曝光量的分组稳健梯度采样

- **objective** 采样 i∼q 加权 p_i/q_i，或明确分组 minimax excess risk；两个方案分别验
- **mechanism** 按规模、组成频率和形成能有标签覆盖分组；盲测最坏 strata；不选测试
- **with_K2** 严格按实际曝光/Token对照
- **with_PRA** 无指针
- **implementation** 数据采样器及测量权重
- **training_and_checkpoint** 需微调，复用现权重
- **required_data** D20000 split 与清晰 E3 分桶
- **planning_cost** ~3e6 Token/臂，可能加代理模型估计组损失
- **minimum_test** 用已存表冻结组支持和风险差、独立验证 NLL/自由生成脱钩
- **stop_condition** 任意组覆盖不足、有效样本下降或只有 NLL 增益即停
- **prior_work** DoReMi 与 P25/P81，是可解释的新对照设计，通常为迁移

## C20 结构等价组分折下的定向补集选择

- **objective** 用已认证 E3 ID 分折，固定目标特征矩匹配最小差异；组等权重
- **mechanism** 先全局 decontaminate，按先验缺口选而非以代理挑正例；校验相同预算随机补集
- **with_K2** 同 K2
- **with_PRA** 无新增指针
- **implementation** 训练数据治理，允许同基础梯度更新
- **training_and_checkpoint** 需重复少量 MLE；可以初始化现模型
- **required_data** 需要未污染可比有标签新增结构；当前未知
- **planning_cost** CPU索引 + 训练试点；未来预算另计
- **minimum_test** 在标签池内做组分桶检验与模型盲留出；绝不把未匹配视为肯定新颖
- **stop_condition** 无额外合格独立结构或等数据预算失效即停
- **prior_work** DSIR/P65/P81 数据质量路线，不能当独立模型创新

## C21 显式区分全路径合法性条件分布和逐步掩码

- **objective** q*(a∣h,C)=p(a∣h)P(C∣ha)/P(C∣h)
- **mechanism** 只在小图穷举演示 C2 局部与支持条件后验不相等。真实部署需估计 U(h)；to-p 先后定义冻结
- **with_K2** 可复用现有权重
- **with_PRA** 无指针改动
- **implementation** 解码前缀估计
- **training_and_checkpoint** 无需重训
- **required_data** 离线完整前缀概率与同后缀反事实缺失
- **planning_cost** CPU 穷举示例；未来成本取决于未知 rollout 数，需要新授权
- **minimum_test** 先穷举小文法与普通 C2 对照，再判断真实前缀是否属于其支持
- **stop_condition** 若只保语法、无等预算净产出或与 ASAp 等价即停
- **prior_work** Grammar-Aligned Decoding 明确覆盖原理；P73 只做可达性
