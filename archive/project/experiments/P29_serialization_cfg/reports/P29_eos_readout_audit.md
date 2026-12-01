# P29 首 EOS 读出核查

【已直接核查】P29 的 C0 与 C2 共同调用 P28 的 `decode_completion`。SHA256 为 `b8c8527c7b0a1128d149fbd04b5dee0af4f6d469c0b40803e8a3ce8d224099a0`。生成记录保留 415 个原始 ID，输入侧 BOS 不在该列表中。读出时检查词表及长度，截取第一个 EOS 前缀，舍弃 EOS 与其后续写及 EOS 填充，再交给原生 SLICES Parser。缺 EOS、空序列、正文 BOS 或非法 ID 单独报告。两组分别使用原 C0 和 P16 C2 采样策略，读出完全共享。

【已直接核查】192 条 P28 FUDGE 生成的原始 ID、正文、首 EOS、状态一致。固定抽取 16 条，覆盖 C0/C2 与通过/失败，重新语法解析和三维重构。每条结构判定与历史相同，可比较端点互配一致，能量差最大为 0 eV/atom。CPU 重放墙钟 19.44 秒。该门在训练前通过。

[重放摘要](../data/eos_gate.json) · [逐条复核](../data/p28_eos_replay/comparisons.csv) · [冻结读出](../../P28_fudge_mbr/src/readout28.py) · [P28 旧 C0 纠正](../../P28_fudge_mbr/reports/P28_P27_C0_readout_reaudit.md)
