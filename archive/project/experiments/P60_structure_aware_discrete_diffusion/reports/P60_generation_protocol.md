# 正式生成请求协议

32 工程不列入推断。通过后执行独立 500×8 主/诊断请求，125 个源晶系条件组，每组四个独立采样请求，统一 −1.0 eV/atom，采样参数 .9/50/.9/415。每 20 请求先共享 B0，由冻结 P46 M3 seed42 step2000 产生；B1 独立 RNG，B2 同 prefix 续写，B3–6 统一验证最优扩散权重及反向配置，C0 单独统计。正式目录另有 20 条 P46 M0（P17 M1 seed42 起点）结构参考，P14 raw MatterGPT 参考以 P30 历史队列区分。保留原始、遮蔽、输出 Token、失败编号与 GPU ledger。正式样本不是三个独立模型 Seed。

[预设 roster](../manifests/requests_main.json) · [预注册](P60_preregistered_analysis.md) · [阶段预算附录](P60_budget_floor_addendum.md)
