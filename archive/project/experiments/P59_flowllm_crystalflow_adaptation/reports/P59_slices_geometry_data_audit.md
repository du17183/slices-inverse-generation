# P26 SLICES 与几何资产

【已直接核查】Dataset A 共 2,379 个 Group ID，train 1,903、validation 238、test 238。全部有 SLICES 及 CIF，2,379/2,379 CIF 字节 SHA 与 manifest 一致。Source Material ID 去重数 2,379。训练工程允许清单为 1,847。测试集只核查既有 SHA/元数据，未读取其几何作配对、选择或估计。P59 按冻结的 7 晶系×3 原子数分箱选取预定上限 63 个，具体为 42 train、19 validation。两个验证分层不足，未从其他分层补齐。

100% 文件可读性的结论只针对 CIF 字节与记录存在。能从参考读回匹配原 SLICES 节点、能完成嵌入以及能训练固定图流是独立的门。

[冻结准入](../configs/cpu_gate.md) · [样本逐行与总体身份](../data_audit/cohort.json) · [实际分层](../data_audit/pair_strata.csv)
