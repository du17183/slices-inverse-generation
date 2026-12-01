# P45 条件潜变量生成

Optimus 以预训练编码器和自回归解码器建立连续潜空间。Latent Thought Models 用显式潜先验和后验变分计算指导 token AR；其推理计算比本项目的所需最小设计复杂。VAR 的离散视觉潜空间可参考多尺度控制，不用于加载图像权重。外部大模型直接加载会改变 SLICES 词表和接口。[Optimus](https://aclanthology.org/2020.emnlp-main.378/) · [官方代码](https://github.com/ChunyuanLI/Optimus) · [LTM](https://arxiv.org/abs/2502.01567) · [LTM 源码](https://github.com/mingluzhao/Latent-Thought-Language-Models) · [VAR](https://arxiv.org/abs/2404.02905)。

【由数据推断】有低维原型数据基础，暂无稳定形成能可辨识证据。建议一项最小模型 z∈R⁸，q(z|S,c) 用两层只读编码器，p(z|c) 用简单对角高斯条件先验。把零初始化的投影 W_z z 加到原属性前缀，不增加位置或词元。学习包含 NLL 与 KL 的条件 ELBO，事先冻结 free-bits/annealing 合同。推理只从先验取 z 后正常执行 C0/C2，避免 P41 人工节点数和边密度计划。测 KL 活跃维度、prior/posterior gap、打乱 z、固定 z 和同预算纯温度对照。重构看过真序列的 oracle z 无法证明可部署生成成功。

有 A 1,847 个训练、238 验证结构。B 的独立训练 21,680 支持无条件结构学习，不可当成新的条件标签。原型成本主观 0.4–1 GPU·h；若引入 B 则保留 P27 等总算力控制。主要风险是强解码器忽略 z、先验错位、训练样本覆盖有限、模式塌缩。P45 不训练 VAE。
