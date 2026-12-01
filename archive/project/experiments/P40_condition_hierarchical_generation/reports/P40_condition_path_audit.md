# P40 MatterGPT 条件路径

【已直接核查】固定源码 SLICES v4.0.2 Git 94ef8e079b69c37138159805e3c701b8df87a5d7。词表 183，窗口 415，通道宽 512，每流 8 层、8 头，采用 Pre-LN 因果自注意力、带残差的 4 倍宽 GELU FFN。首部条件是内存中的向量，无独立词表 ID。 [Embedding 与网络](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L186-L205) · [Attention 与 FFN](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L135-L178) · [双流前向与交叉熵](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L268-L328) · [原生采样](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py#L330)

~~~mermaid
flowchart LR
  X[SLICES IDs] --> E[Token + 位置 + Type 1]
  P[形成能数值] --> LP[Linear 1→512 + Type 0]
  S[晶系 one-hot] --> LS[Linear 7→512 + Type 2]
  LP --> A[前插属性向量 · 8 层因果 Transformer]
  E --> A
  LS --> C[前插晶系向量 · 8 层因果 Transformer]
  E --> C
  A --> F[通道拼接 · Linear 1024→512]
  C --> F
  F --> H[LayerNorm · 183 类 LM Head]
  H --> O[去掉条件位置 · next-token CE / 固定解码]
~~~

属性输入为 p=W_E E+b_E+e₀，晶系输入为 s=W_S onehot(S)+b_S+e₂。普通 token 通过因果注意力读到前插向量。P40 用历史 P30 KV 续写，两个流均保留条件首位置。CPU 比较原生 logits 的最大绝对差为 3.815e−6，晶系流逐位不变。原作者重算式采样也保留条件。 [CPU 合同](../data/cpu_gate.json) · [诊断实现](../src/core40.py)

| 事项 | 原生 P14/P30 eform seed42 | P27 T0 seed42 辅助诊断 |
|---|---|---|
| 训练与推理值 | FP32 原 eV/atom | FP32 (E−μ)/σ，μ=−1.203726206、σ=1.047674895 |
| 训练记录 | 历史 1,903 行，均值 −1.219290501 | 去重隔离 1,847 组 |
| min–max 与截断 | 无 | z-score，无 min–max 截断 |
| 缺失与批对齐 | 原生没有学习过的缺条件哨兵。P40 拒绝非有限值，按 ID 绑定属性、晶系、Token | Train 拟合转换，推理沿用。两个权重严禁混用输入口径 |
| CE 截止 | 原生 CE 包含传入的 PAD。P40 教师统计截至首 EOS | 训练中首 EOS 后置 −100。P40 同口径读出 |
| 零的含义 | 原始数值 0，训练中 3 例，仍产生仿射条件向量 | z=0 为训练均值，条件向量仍在 |

【已直接核查】覆盖路径未发现归一化错误。若 z=(E−μ)/σ，则 W'=σW、b'=b+μW 与原仿射相同。真权重 CPU 最大 logit 差 3.815e−6。冻结的线性重参数化即数值对照，未训练新的编码器。 [Dataset](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/dataset.py) · [原始训练](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/train.py) · [P27 z-score 与 mask](../../P27_pretrain_transfer/src/model27.py#L62-L85)

## 相同真实前缀比较 −0.5 与 −2.0

中部普通 token 隐藏统计，按 64 个验证结构平均。全部位置（条件、BOS、各四分位、末位及事件）和重抽区间已保存。

| 层 | L2 | 差 RMS | cosine | 两目标平均 RMS | 相对 RMS 差 |
|---|---:|---:|---:|---:|---:|
| prop0 | 0.0000 | 0.0000 | 1.0000 | 0.0254 | 0.0000 |
| prop1 | 1.9246 | 0.0851 | 0.9896 | 0.7215 | 0.1171 |
| prop2 | 5.6060 | 0.2478 | 0.9685 | 1.0612 | 0.2350 |
| prop3 | 8.0180 | 0.3544 | 0.9586 | 1.2923 | 0.2745 |
| prop4 | 9.2558 | 0.4091 | 0.9583 | 1.4751 | 0.2785 |
| prop5 | 10.2972 | 0.4551 | 0.9553 | 1.5878 | 0.2900 |
| prop6 | 11.3303 | 0.5007 | 0.9548 | 1.7422 | 0.2925 |
| prop7 | 12.4930 | 0.5521 | 0.9542 | 1.8968 | 0.2964 |
| prop8 | 13.4174 | 0.5930 | 0.9525 | 2.0143 | 0.3013 |
| sym8 | 0.0000 | 0.0000 | 1.0000 | 1.8876 | 0.0000 |
| fusion | 8.8063 | 0.3892 | 0.9878 | 2.5229 | 0.1565 |
| head_input | 3.6404 | 0.1609 | 0.9879 | 1.0850 | 0.1483 |

| 事件 | logits 差 RMS | KL 高→低 | 对称 KL | JSD | 概率 TV | top-1 改变率 | top-5 Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 0.3330 | 0.0876 | 0.1037 | 0.0175 | 0.0693 | 0.0814 | 0.8278 |
| Node | 0.9458 | 0.9070 | 1.1163 | 0.1762 | 0.4049 | 0.4565 | 0.3912 |
| U | 0.2844 | 0.0364 | 0.0531 | 0.0079 | 0.0327 | 0.0249 | 0.8142 |
| V | 0.2593 | 0.0268 | 0.0256 | 0.0060 | 0.0542 | 0.0979 | 0.8763 |
| periodic | 0.2535 | 0.0125 | 0.0130 | 0.0031 | 0.0438 | 0.0438 | 0.9139 |
| EOS | 0.2127 | 0.0347 | 0.0348 | 0.0085 | 0.0733 | 0.0469 | 0.9740 |
| Header | 0.5113 | 0.0216 | 0.0221 | 0.0053 | 0.0411 | 0.0212 | 0.7815 |

【由数据推断】普通 Token 的直接输入相同。条件影响在第一层注意力后可见，属性流中部 RMS 差自第 1 层约 .085 增至第 8 层约 .593。晶系负对照对该干预不变。融合与归一化后度量尺度改变，但输出差异依旧可辨。本实验未观察到逐层遗忘。元素事件反应远强于端点与周期边。 [逐层与余弦](../data/teacher_layers.csv) · [概率](../data/teacher_metrics.csv) · [消融及生成](P40_counterfactual_condition_analysis.md)

## 固定权重身份

- experiments/baseline_eform_seed42/baseline.pt · 9ad96e171646421ddf61bed23ec85a90f61217054cc565aa5773df33901858ab
- experiments/P27_pretrain_transfer/runs/42/T0/model.pt · 741d8c06901a99a1eaf371f5e368aeb26fa6fd0cbcd7666e05112b06c04fb6a9
