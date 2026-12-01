# P17 多属性 Memory、Cross-Attention 与 Dynamic Gate

本研究为 **MatterGPT v4.0.2 工程基线上的算法实验**，沿用 P14 的开发语料。作者完整 Alex-20 归档仍未认证。

## 基座与插入点

原始模型含属性和晶系两条各 8 层、512 隐维、8 头的因果流。两个条件各自在原流开头占一项。属性的多个原始标量由单个 `prop_nn` 线性层联合映射，晶系使用 7 项 one-hot。两个因果流的隐状态拼接并过原融合层、归一化、词表头。原始数据入口传入物理量原尺度，未使用均值与标准差。P17 保留原有注入和晶系流，在属性流第 3、6、8 层后加入残差模块，避免在全部层重复开销。

## 独立 Memory

使用 1,903 个训练代表的总体均值和标准差。形成能 μ=−1.219290501 eV/atom、σ=1.051459596 eV/atom。带隙 μ=0.779757015 eV、σ=1.457587114 eV。每属性使用独立的向量斜率和类型向量，构造 Eⱼ=(cⱼ−μⱼ)/σⱼ·wⱼ+eⱼ。验证及测试标签未参与。掩码属性在扩展通路中不可见，原属性注入用对应训练均值填补遮蔽标量。全缺失只开放一个可训练空条件位避免全掩码 softmax。实验使用完整条件。单属性任务只有一个有效 Memory token，Q/K 的权重选择在数学上退化，仍可学习 Value 与输出。对多属性选择的核心检验以联合条件为主。

## 交叉注意力与门控

对属性流因果隐状态 H 先归一化，按 head 计算 Q=LN(H)Wq、K=CWk、V=CWv。A=softmax(QKᵀ/√dhead+mask)V。M2 用 H′=H+WoA。M3 用 H′=H+sigmoid(Wg[LN(H);A]+bg)⊙WoA，每位置每通道独立。扩展干路保留原始 causal SDPA。Memory 仅来自外部条件，无未来 token。三处输出投影与 bias 均为零初始化，初值逐位恢复预训练输出。第一步可训练输出投影，其余分支待残差非零后出现梯度。实现支持显式关闭扩展后直接调用原 forward。

## 继续训练分类与参数对照

M0 原权重只推理。M1 同权重无扩展继续训练。M2 加独立 Memory 与 Cross-Attention。M3 再加动态门控。M4 读取同一个属性 Memory 的有效成员均值，用普通两层联合残差 MLP，单点内宽 2d，调节层归一化使总参数与 M3 逐项精确相等。M4 对照控制参数量且保留对条件的访问。M2−M1 是 Memory 加 Cross-Attention 的组合效果，当前没有把 Memory 单独随机化。M3−M2 识别增加可学习 gate 后的策略差，但 gate 同时增加参数，因此与 M4 的精确参数对照联合解读。

[实现](../src/core.py) · [训练集统计](../configs/normalization_train_only.json) · [冻结计划](../configs/preregistered.md) · [P14 原生模型](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L268)
