# P36 约束概率蒸馏

【已直接核查】采样逐前缀调用冻结 State.allowed(415−t, 2)，并与缓存版候选逐项核对。采样顺序为原生 logits 除以 0.9、应用 C2 掩码、top-k 50、top-p 0.9、归一化及抽样。首 EOS 后的 PAD 只用于冻结入口兼容。监督与概率带使用实际前缀至首 EOS，包含该 EOS。按冻结 P28 读出处理异常 BOS、无 EOS 和空正文。[C2 与采样](../src/sample36.py) · [冻结 P28 读出](../../P28_fudge_mbr/src/readout28.py)

本实验的教师目标为 \(q(v)=\operatorname{Softmax}(z_T/T+M_t)_v\)，\(T=1\)，在 top-k/top-p 前保存。学生 \(p(v)=\operatorname{Softmax}(z_S/T)_v\) 对整个 183 词表归一化。以 FP32 计算 \(\ell=T^2\sum_{q(v)>0}q(v)(\log q(v)-\log p(v))\)。非法类的零概率项通过有限值处理消除 \(0(-\infty)\)。学生训练不在 logits 上施加 C2 掩码。K3 与 K4 使用同一 D1/D3 序列与顺序，共用 EOS、等监督量。K3 训练全序列真词 CE，K4 训练所有有效位置的前向 KL。[实现及 CPU 梯度检查](../src/common36.py) · [训练入口](../src/student36.py) · [CPU 回执](../data/cpu_contract.json)

【推导】令 \(A\) 为当前合法集，\(p_A=p(\cdot\mid A)\)，则
\[
D_{\rm KL}(q\Vert p)=D_{\rm KL}(q\Vert p_A)-\log p(A).
\]
第一项蒸馏合法词之间的相对分布，第二项把质量移出非法词。相对学生 logits 的梯度为 \(T(p-q)\)。在独立 logit 的局部模型上，非法类梯度正向，因此下降方向压低非法词。共享主干、跨前缀干扰以及有限步数使这一点不自动推广到自由生成。反向 KL 在教师严格置零但学生仍给非法词正概率时发散。GKD 的散度选择与 P36 的零概率约束不能直接互换。[原始温度蒸馏](https://arxiv.org/abs/1503.02531) · [GKD](https://arxiv.org/html/2306.13649)

【已直接核查】空候选集、非法数值和词表错位为硬失败。合法质量变化、合法集内 KL、非法 top-1、EOS 与关键 token 阶段均可按验证前缀归因。主实验固定全有效词位置，单独训练仅 C2 受限位或仅 U/V/EOS 的消融与 K5 依赖主门通过。前缀诊断按角色投影只用于分析。[门禁](../config/gates.md) · [诊断实现](../src/student36.py)
