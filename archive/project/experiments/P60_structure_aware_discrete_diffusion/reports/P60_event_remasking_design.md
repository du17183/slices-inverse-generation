# 三类遮蔽共用同权重

固定 20% 向上取整的可编辑边数 k。B3 在边 token 池均匀抽 3k 个索引，B4 在全部边中均匀抽 k 个完整事件，B5 选 k 个共享端点连接事件，B6 按 B5 特征分层随机抽 k 个事件。B3 限相同边 Token 池以保证可编辑的组成和 EOS 一致。每臂使用同一初始、同属性、16 次 DDPM reverse、同 RNG 形状和同一回合；整事件随机策略只是 GenMol 风格选区。合法性检验在反向完成后，失败或未运行遮蔽都进入正式分母。没有部署重试择优。

[冻结策略](../configs/generation.json) · [回放与策略日志](../generation/) · [遮蔽验证](../metrics/paired_mask_audit.json)
