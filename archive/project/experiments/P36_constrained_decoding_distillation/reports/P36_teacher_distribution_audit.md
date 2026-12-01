# P36 教师分布审计

【已直接核查】CPU 检查 714 个真实前缀，冻结原始 C2 与快掩码、P35 候选逐项一致。真实 GPU 上 127 个前缀由原生全前向和增量缓存独立计算，最大 logits 差 5.84e-06，最大 TV 1.06e-06，采样正支持集变化 0。采样时逐位置再次核对快掩码与原始 State。异常、空候选和出支持集的词不能进入训练。[CPU 回执](../data/cpu_contract.json) · [GPU 回执](../data/gpu_parity.json)

保存 336 条请求的 57,722 个有效前缀。每条带原始 IDs、首 EOS、原生 logits、合法位图、当前图状态、无截断的概率、实际抽样概率及所选词 logp。复算最大绝对误差为 KD 2.98e-07、抽样 3.58e-07。55,675 个位置的两分布最大坐标差超过 3e-06，56,241 个位置的支持集不同。训练只使用合法完整分布。没有以截断后的尾零概率替代 C2 非法词零概率。[复算与批 SHA](../data/teacher_distribution_receipt.json) · [概率索引](../runs/teacher/probability_manifest.csv)
