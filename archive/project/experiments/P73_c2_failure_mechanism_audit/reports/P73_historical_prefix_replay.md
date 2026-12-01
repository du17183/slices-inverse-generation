# 实际 Token 和历史前缀重放

【已直接核查】C2 1,500/1,500 序列未发现被原规则禁止的实际 Token。1,466 条合法遇到首 EOS 并核对尾部填充。34 条使用全部 415 槽而没有 EOS。拒绝 EOS 位置、masked_steps、dead_step、首次 EOS 均和原日志一致。C0 在事后 C2 规则下有 521 条到达合法 EOS，979 条出现排除，C0 自身没有这些掩码。

完整状态文件包括 305,021 个 BOS 后、Token 消费前的 C2 状态。节点声明和已提交有向边由增量字段保存，按请求和位置连接即可复原任一完整前缀。真实 C2 失败 253 条都保留最后成功 Token、最后完成边、失败位置或后端阶段。

P55 已保存的 16,693 个对照位置掩码一致，P57 七份真实冻结前缀按原状态机重放。P55/P57 的结果仅作代码回归，P71 概率仍不可得。 [P55旧结论](../../P55_constraint_triggered_mtp/reports/P55_decision.md) · [P57分支回退合同](../../P57_grammar_addressed_ssm_memory/reports/P57A_c2_branch_rollback.md) · [核验账本](../feasibility_verifier/results.json)
