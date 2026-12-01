# P24 ICL-SC 迁移

I0 训练完整正文及首 EOS。I1 按固定 0.3 只监督后缀。I2 从 0.6 开始，以 `floor(真实长度×p)` 确定遮蔽标签数，验证完整目标 NLL 停滞时下降 0.3，零前缀阶段按 patience 结束。360 步为 Pilot 硬帽，其他臂对齐 I2 实际步数。M0 额外记录原生含 PAD CE 对照，所有臂都从同一个 P17 M1 初始化。I1/I2 遵循官方 BART 的有效 token 批归一。保留共同输入、完整原生位置索引、条件属性和晶系、因果 mask 和推理签名。I3 暂缓。 [冻结设计](../configs/preregistered.md) · [原方法](https://aclanthology.org/2023.acl-long.666.pdf)

CPU 用 64 个真实训练样本核对 p=0.0/0.3/0.6 的掩码和执行官方源码所得标签相同，首 EOS 始终监督。合成 logits 检查 loss/梯度；对真实网络篡改未来输入，历史 logits 一致，原生完整目标和独立 CE 对齐，改变属性时 logits 有响应。验证读出入口修复后以 32 个真实验证样本复查。 [七项通过](../logs/cpu_test_final.log) · [验证读出复查](../logs/validation_cpu_retry.log)
