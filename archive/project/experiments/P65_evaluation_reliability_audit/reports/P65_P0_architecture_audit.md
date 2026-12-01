# P0 架构、输入与身份

【已直接核查】 P0 是冻结的 NequIP-OAM-L v0.1 编译 TorchScript 势，SHA256 `d5471e528161b67b74391917e190aefcac87b4dc8650eb7b2af4ec56aa6bd04e`。项目包装器用 ASE 传原子种类、笛卡尔位置、周期晶胞，经邻居图和周期边位移输入等变势。元素映射和几何消息参与总势能计算。部署包可核实这是预训练的原子能量模型。配位通过邻居关系间接进入，空间群未作为显式条件传入。形成能使用
\[
\widehat E_{f}(R,L,Z)=[E_{\mathrm{NequIP-L}}(R,L,Z)-\sum_Z n_Z\mu_Z^{\mathrm{MP}}]/N.
\]
项目没有再拟合 P0，也没有对输入能量标签做 z-score。P64 通过 NequIP-S 弛豫后的端点使用 L 能量，本轮在已存数据库 CIF 上只做 L CPU 单点，输入分布有差别。原始 EOS 和结构判定未动。[权重和来源 SHA](../p0_validation/model_identity.json) · [CPU 形成能计算](../../../scripts/property_proxy.py#L37) · [端点评估](../../../scripts/evaluate.py#L35) · [S/L 后端](../../../repositories/SLICES-v4.0.2/src/slices/relax_backends.py#L396)

【已直接核查】 官方发布披露 OMat24、sAlex、MPtrj。【未核查】 本地部署权重未附可逐结构比对的上游训练/验证/测试清单、训练曲线或精确 release loss 权重。上游快照、弛豫轨迹与本地 MP-20 可能重叠，无法给出排除证书。项目报告中的留出划分仅证明相对可恢复的本地训练范围隔离。是否主要利用组成由误差和同组成比较解释。 [NequIP OAM-L 模型卡](https://www.nequip.net/models/mir-group/NequIP-OAM-L%3A0.1) · [v0.1 发布归档](https://zenodo.org/records/18775904)
