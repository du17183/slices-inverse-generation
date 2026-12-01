# P17 来源与 checkpoint 兼容性

**CPU 合同通过。** 来源为固定 SLICES v4.0.2 的 MatterGPT，commit `94ef8e079b69c37138159805e3c701b8df87a5d7`。使用 `experiments/baseline_{eform,bandgap,joint}_seed{42,43,44}/baseline.pt`，逐文件验证 P14 provenance SHA。全部 checkpoint 以 `weights_only=True` 读入，先严格加载没有扩展参数的原生架构，再在独立命名空间建立 Memory 和残差层。P14 只保存 state_dict。M1–M4 fresh AdamW 与同超参调度，均更新原基座，没恢复历史优化器。

沿用无跨分组结构同一项的冻结 train 1,903、val 238、test 238。每任务相同词表双射 183、原窗口 415、官方空格分词，首 token 与 EOS/PAD 兼容。原 targets 为 −1 eV/atom 和 2 eV，晶系按原七类请求模板，共用新采样批。训练采用同任务同 seed 数据排列，实际训练排列 SHA 相同。模型权重与不同模型的扩展参数明确区别。

Toy 之外使用真实 P14 权重进行 CPU 办法验证。M2/M3/M4 开启时的零初始化和关闭输出完全一致。对激活后的真实扩展，变换第 8 及后续 token，过去 7 个位置的 logits 和融合隐藏状态做最大绝对差校验。掩码位换成 NaN 后输出逐位不变，且全缺失回退到显式空位。不同有限属性可改变 logits。实验只有完整属性输入，遮蔽属于接口验证。

P17 的 C0/C2 调用 P16 的 `generate.decode`，其内复用 P15 冻结 `State.allowed`。两次正式入口的依赖同名错误均停在 CUDA 初始化前，未生成正式候选。调整模块导入顺序后复用原 pilot，不更换模型、参数或评分。所有失败和原始来源快照独立保留。运行期计算缓存单独通过原始全前缀对照。

[P14 基线](../../../reports/baseline_report.md) · [P15 诊断](../../../p15_20261122/reports/P15_sampling_diagnosis.md) · [P16 决策](../../P16_constraint_validation/reports/P16_decision.md) · [CPU 验证](../data/cpu_contract.json) · [首次入口失败](../logs/attempt1_import) · [第二次入口失败](../logs/attempt2_import)
