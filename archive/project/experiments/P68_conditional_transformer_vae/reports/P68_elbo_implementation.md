# ELBO 工程合同

`seq_nll` 在 FP32 中按序列累加交叉熵，IGNORE -100，EOS 有效。A3 对角高斯 KL、精度和轨迹均逐位置显式累计。使用独立的 posterior reparameterization RNG。训练的 β<1 部分属于 annealed objective，`latent_analysis/validation_summary` 中每个里程碑的标准 ELBO 一律用 β=1。按 token 和每条请求发布 NLL，二者统计单位不同。

CPU 用 `torch.distributions.kl_divergence` 独立检查逐项数值。验证梯度进入 encoder token、q、p 和注入投影，额外 padding 不影响 q。Reconstruction accuracy 使用已保存 held-validation z 和最终模型，按原有效 Token 及完整序列精确匹配统计，区别于自由生成成功率。
