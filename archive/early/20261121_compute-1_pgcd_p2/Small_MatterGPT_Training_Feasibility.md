# 小规模 MatterGPT 兼容基线可行性

**路线 C 可准备【由数据推断】。** 用 SLICES v4.0.2 对应模型、训练机制和本地发布数据训练一个新 checkpoint。四臂共享该文件 SHA、配置、词表和归一化，按预先冻结的最佳 validation CE 选一次 checkpoint，各臂均不能凭生成结果重选。

| 项目 | 合同草案 |
|---|---|
| 源码 | 使用 SLICES v4.0.2 提交 94ef8e079b69c37138159805e3c701b8df87a5d7 的 MatterGPT。新增薄 wrapper 固定输入和切分，源文件不动。 |
| 数据来源及划分 | 官方现有开发 CSV 共 2,383 行，原 split 1,906 / 477。原公开 CSV 跨折有结构等价疑点，优先用 P1.5 冻结并去重后的 1,903 / 238 / 238 分组切分，保存了 SHA 与匹配审计。训练脚本示例指向缺失的 reduce_zero CSV。所用数据有零带隙，不能当作完整 Alex-20 或官方同一过滤设置。 |
| 结构及输入 | 183 个 token ID，block_size=415，num_props=2，8 层 × 两栈，8 头，宽 512，晶系维度 7。选择了联合训练脚本的 512 宽协议。随源码附存的 256 宽 INI 仅记录为另一配置。 |
| 训练和选择 | 先冻结一个初始化种子、batch 36、20 epoch、lr 3.3e−4、按同接口输入形成能/带隙与晶系。53 个训练批/轮，约 1,060 个更新。只以 validation CE 最小选模型，记录每步、有限性和固定配置下的留出 CE，test 用于一次未选模评估。主对照前锁本地 SHA，不以任何一个臂的成功率选 checkpoint。 |
| 前置门 | 训练前核对官方词表文件与 dataset stoi/itos、长度和各折的结构身份，CPU 进行小批 teacher-forcing 张量合同设计。GPU 授权后再核对 attention 后端、依赖、dtype/AMP、strict load 和固定种子。未来诊断超限、非有限值、依赖或任何身份异常立即停，保留证据。 |

【已直接核查】P1.6 三次同宽历史训练每次 97.06–98.35 秒，约 0.027 GPU·h 训练计时。模型 51,371,008 参数，峰值 allocated 约 6,278–6,279 MiB，reserved 约 6,668–6,698 MiB。历史脚本自报 native CUDA fp16 AMP，训练计时不含完整的冷启动、最后 test 与后续生成。该测量属于本地历史入口，不是未改动官方入口的实测。 [实测账本](../../slices_baseline_diagnostic_20261120/p16_20261120/results/p16/multiseed_training.csv) · [历史训练入口:43](../../slices_baseline_diagnostic_20261120/p16_20261120/src/train_seed.py#L43)

【由数据推断】同规模同类 GPU 的训练任务建议规划 1 张 H20、3–10 分钟持卡（0.05–0.17 GPU·h），含加载、验证和落盘余量。报价对 attention 后端、共享波动、冷启动和存储敏感，单独批准后才能实测。四臂生成、几何重建与性质评价另算，不能由这段训练成本推得。完整 280,033 条 Alex-20 的同配置训练费用未核查。小模型结果可支持对小模型的算法消融，模型规模、训练集和作者权重的外推仍需独立验证。

[标签与开发数据审计](../../slices_baseline_diagnostic_20261120/reports/P0_data_audit.md) · [固定分组清单](../../slices_baseline_diagnostic_20261120/p15_20261120/configs/split_manifest_v2.json) · [切分 SHA](../../slices_baseline_diagnostic_20261120/p15_20261120/configs/split_SHA256SUMS) · [M1/PGCD 公平对照](M1_PGCD_Fair_Comparison_Protocol.md)

【已直接核查】重新静态扫描冻结三折后，确认与 release 的 token→ID 全表相等，标签数值有限，最大内容长度分别 414、381、371，无跨折精确同串。训练折有 1,223 个零带隙标签，故性质命中要同时报告各目标的有效分母，不能外推到过滤金属后的原论文队列。 [本轮输入身份清单](audit/frozen_training_inputs.json)
