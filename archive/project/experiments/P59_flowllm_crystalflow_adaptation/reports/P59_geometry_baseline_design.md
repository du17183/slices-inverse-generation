# 同初始 CIF、同拓扑的强对照

| 编号 | 定义 | 当前实证 |
|---|---|---|
| B0 | 原生 SLI2Cry Stage 1–3，原 GFN-FF + 冻结 NequIP OAM 后端 | 七条原生 Stage 3 工程检查。使用 SLICES 默认 BFGS，fmax=0.2 eV/Å，steps=100 配置及原后端实现。有点改变 Stage 2 图，因此另报同初始 CIF 固定图合格率 |
| B1 | 从同一个 X0 以传统力/应力优化。使用原生 BFGS 同势与同预算接口；增加相同拓扑验收的 B1-r，拒绝时回退至合法 X0 | 同起点对照已定义，除 B0 外未新运行力场比较 |
| B2 | FlowLLM/FlowMM 官方几何流 | 原模型可接初始化几何，缺整数图合同。官方结构生成指标列参考 |
| B3 | CrystalFlow 官方几何流 | 组成固定的 CSP 与固定边的几何精修分开报告 |
| B4 | SLICES 整数图条件化残差流 | 数学和数据接口；STOP 无训练 |

势和成本核查。GFN-FF 是通用紧束缚背景的经验力场候选，当前 SLI2Cry 配有 xTB 后端，输入元素、晶格和坐标。它不提供原生 EconNN 保证。M3GNet 是周期图神经网络，训练源为 MP 弛豫，支持元素须由发布版本和样本联合核查，可经 ASE 优化。MatterSim 源码和模型说明用于多条件材料势，存在不同 1M/5M 版本。CHGNet 的 MP 轨迹训练与可预测局部磁矩的 ASE 封装另有公开来源。后二者虽有 MatterGen 历史资产，未在 SLI2Cry P59 相同环境完成版本、元素覆盖和质量证据锁，不列作本轮实测。冻结实际 B0 选 OAM 系列其一，不将 OAM、MP2020 能量或不同势的绝对值直接相减。各势的元素支持结果需在以后拟比较的全原子集合逐条验证。所有势在仅优化坐标/晶胞时可以固定 N/Z，保持图须同 validator。

固定图性能用同一个节点证书、X0、停止判据、匹配阈值和输入分母。非同起点或改变边的官方输出从这张比较表独立。B0 原生端点保留，以免合格图中因过高失败率造成只看成功样本的偏差。

[xtb/GFN-FF](https://github.com/grimme-lab/xtb) · [M3GNet](https://github.com/materialsvirtuallab/m3gnet) · [MatterSim](https://github.com/microsoft/mattersim) · [CHGNet](https://github.com/CederGroupHub/chgnet) · [OAM 说明](https://nequip.readthedocs.io/en/develop/guide/getting-started/foundation_potentials.html) · [实际 B0 记录](../data_audit/stage3_results.json)
