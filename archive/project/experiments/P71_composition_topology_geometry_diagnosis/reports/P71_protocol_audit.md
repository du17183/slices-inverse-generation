# 冻结模型、输入与重构身份

【已直接核查】P30-A 的 300 个重复请求共享 9 个 Frozen 检查点、27 个配对请求组、目标和采样种子、T=.9、top-k=50、top-p=.9、415 输出窗口和 E3 阈值。P71 逐一校验 9 个二进制权重、配置及 183 ID 词表，并保持原生 C0/P30 C2 mask。

自然生成调用历史的 P30 decode。节点前缀仅通过 KV 的既有逐位置方法预填，C2 状态逐 token 预读，其余时步用冻结 mask 和原采样器。前缀在 415 窗口内计数，同一次前缀预填不采样、不消费采样 RNG。C0/C2 请求组种子匹配，token 轨迹可随合法集合分叉。

重构用 P17 的原 P14 评估入口，SLICES v4.0.2、econnn、GFN-FF 和 NequIP S+L CPU、BFGS、历史单例重构超时 90 秒，外部总候选超时 90 秒。保持原合理结构验证。历史与 P71 侧使用共同代码和数值协议，各自列结果。

[P70 原配置锁](../../P70_structural_diversity_root_cause/source_audit/protocol_identity.json) · [P71 资产和 SHA](../manifests/input_lock.json) · [实验请求锁](../manifests/formal_freeze.json)
