# P0 数据与权重

**PASS（仓库开发输入）／INCONCLUSIVE（论文原始基线复现）。** 上轮工作目录已删除，本次新检出 94ef8e079b69c37138159805e3c701b8df87a5d7。

- MatterGPT/0_dataset/train_data.csv 有 1,906 条，val_data.csv 有 477 条，字段为 SLICES、形成能、带隙、晶系。各臂及跨臂精确同串数均为 0。训练词表由官方代码读取 train+val，存在验证集词表和长度提前可见。结构等价级泄漏仍未关闭。
- cifs_filtered.json 有 2,383 条，字段为 CIF、形成能和带隙，无材料 ID 或 split。CSV 无结构 ID，行序无法证实一一对应。无独立 hold-out 测试集。
- 5_train_eform_bandgap.sh 指向的 train_data_reduce_zero.csv 和 val_data_reduce_zero.csv 不在源码树。使用官方 train.py 默认的上述数据，已知包含零带隙。保留原文件和划分。
- 官方源码树 1_train_generate/model 有 ini 与词表，无 .pt。联合 ini 为 8 层/256 隐维，与训练 shell 的 512 隐维另属配置。旧 HF MatterGPT 是 12 层/768 隐维、单 Transformer、132 词符，静态不兼容当前双分支。DXL 搜索未发现当前兼容权重。
- 完整 Alex-20 和上轮 HF 参考集当前不在磁盘。MatterGPT Zenodo 10.5281/zenodo.16879675 页面归档约 1.3 GB、标签 CSV 约 116 MB。该归档权重与现行双分支是否兼容未闭合，且先前归档访问返回 403。大型数据待单独确认；仓库开发数据足够完成本轮小样本诊断。

[官方仓库](https://github.com/xiaohang007/SLICES/tree/94ef8e079b69c37138159805e3c701b8df87a5d7) · [旧 HF 模型](https://huggingface.co/xiaohang07/MatterGPT) · [Zenodo](https://zenodo.org/records/16879675)。

## CIF 对应线索与跨集匹配补查

两种性质各保留 8 位小数作联合键，2383 条 CSV 与 CIF 的标签记录可按多重集完全对齐。2380 条各自有唯一键，另外 3 条共享一组键且可归入同一划分，无法据此逐行对应。CIF 原文的重复数为 0。

按标签推断的 train 1906 与 val 477 条 CIF 均可解析。在 15 个相同约化组成的跨集结构对中，按仓库 StructureMatcher 容差识别出 1 对匹配。该发现依赖标签关联及匹配器口径，说明验证集可能含结构层面的重叠。没有删除这一对或重做划分。身份、歧义记录和匹配器设置见 `results/baseline/data_identity_audit.json` 与 `scripts/audit_data_identity.py`。

如需还原论文级基线，先核对 [作者归档](https://zenodo.org/records/16879675) 中权重的架构身份、CIF 来源和集合切分，可由用户提供已存归档避免重复下载。1.3 GB 数据在假设 1–10 MB/s 的实际吞吐下单纯传输约 2–22 分钟，未计校验、解包和限流。完整 Alex-20 资产、确切规模和同配置训练所需 GPU 时数尚未核查。
