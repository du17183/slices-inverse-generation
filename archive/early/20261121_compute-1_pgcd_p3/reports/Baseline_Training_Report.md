# 统一 MatterGPT 基线准备与数据审计

**数据与词表 PASS，训练 BLOCKED。** GPU 3 的宿主机只读检查显示空闲。P3 第 3 步的周期秩策略准入失败，按附件执行顺序，未进入训练或模型验收。本轮新 checkpoint 数为 0。 [停止依据](GO_STOP_Decision.md) · [资源快照](../audit/environment.json)

## 冻结数据

v4.0.2 Git 提交为 94ef8e079b69c37138159805e3c701b8df87a5d7。使用 P2 已认证的 P1.5 划分。2,383 条原记录在 P1.5 的坐标匹配下去掉 4 条等价代表，P3 有效总量 2,379。逐条按 CIF 代表索引和原 CSV 行身份核验，未重划分。匹配器使用同约化组成的原始 CIF、ElementComparator、原胞匹配、允许尺度缩放，ltol=0.2、stol=0.3、angle_tol=5°，无 supercell 匹配。另检查同组成的精确带标签商图同构，对原子重编号、边顺序及方向翻转不变。该项不穷举任意顶点像移选规、整数晶格变换或超胞等价。

| 已直接核查 | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| 样本数 | 1,903 | 238 | 238 |
| 完全重复文本 | 0 | 0 | 0 |
| 原子数 min／中位数／max | 1／10／20 | 1／10／20 | 1／10／20 |
| 内容 token 数 min／中位数／max | 22／126／414 | 29／132／381 | 21／122.5／371 |
| 涉及元素数 | 86 | 83 | 80 |
| 独立精确秩 3 | 1,903 | 238 | 238 |
| 商图分量 1／2 | 1,902／1 | 238／0 | 238／0 |
| 官方严格检查通过（沿用已认证 P1 同行） | 1,903 | 238 | 238 |
| 形成能原标签中位数，eV/atom | −0.7872 | −0.9754 | −0.8534 |
| 带隙原标签中位数，eV | 0 | 0 | 0 |
| 零带隙个数 | 1,223 | 133 | 150 |
| 缺失／非有限标签 | 0／0 | 0／0 | 0／0 |
| 词表外／超过 415 | 0／0 | 0／0 | 0／0 |

测得 8 个约化组成跨折，涉及 9 对跨折同组成记录。对全部 39 对同组成记录，现用匹配器给出 0 对等价结构，精确带标签图同构也为 0。组成重叠仍应披露。性质列有两项有限数值，未逐样本重做 DFT。逐折元素频数、原子与图规模、token 数和性质分位数见 JSON。测试折只做身份、统计与泄漏审计。它没有用于决定规则或参数。 [数据审计](../audit/dataset_audit.json) · [词表审计](../audit/tokenizer_audit.json) · [旧划分摘要](../../../slices_baseline_diagnostic_20261120/p15_20261120/configs/split_manifest_v2.json)

历史重建控制可按精确序列关联到冻结 train 11 条、val 0 条、test 1 条。Train 的 11 条 Stage 1、Stage 2、完整结构、NequIP 收敛均 11/11，最终与参考匹配 10/11。Test 的单条各项为 1/1，只列历史数据覆盖。它们是很小的既有控制集，无法支撑逐秩或整折重建率，尤其无法预测低秩图能否重建。 [历史逐项记录](../../../slices_baseline_diagnostic_20261120/results/baseline/reference_controls/decode/decode_progress.jsonl) · [最终匹配](../../../slices_baseline_diagnostic_20261120/results/baseline/reference_controls/match.json)

## 训练入口准备

Python 3.10.12、PyTorch 2.9.0+cu128，CUDA 构建版本 12.8，未初始化。保持官方双分支、183 个 token、415 上限、8 层×两栈、8 头、512 隐维。种子 42、batch 36、P2 预算 20 轮、lr 3.3e−4，继承官方 AdamW 参数、梯度裁剪和调度。历史 P2 成本参考使用 20 轮满额版，和官方 trainer 的 early stop 实现差异为 patience 到达后保留 20 轮，日志中须记录此实现口径。实际运行入口需采用同一已锁选轮口径，成本估计 3–10 分钟仅为建模参考。 [CPU 环境](../audit/python_runtime.json) · [训练配置](../training/configs/train_contract.json) · [历史成本](../../../slices_baseline_diagnostic_20261120/p16_20261120/results/p16/multiseed_training.csv)

上游 dataset 用小于号同时承担首 EOS 和尾部填充，目标整体左移一位，模型默认 CE 没有屏蔽任何 PAD。P3 外部 loss 保留所有内容和第一个 EOS，屏蔽之后的同 ID 位置；415 内容无显式 EOS 的路径保留每一项。词表、向前计算和条件输入保持官方定义。CPU 合成测试验证了逐位 mask、和切片 CE 的一致性、尾部无梯度、EOS 有梯度、415 边界、错误目标拒绝。三折纯尾部 PAD 分别占总位置约 65.24%、65.42%、66.61%，这些是位置数占比。屏蔽后有效训练 loss 中该项贡献为 0，未屏蔽诊断 loss 占比需将来实测。不能把历史未屏蔽 CE 与新 CE 当作同口径。 [原 Dataset](../../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/dataset.py#L47) · [原 CE](../../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/model.py#L323) · [CPU loss](../training/masked_ar_loss.py) · [测试](../training/logs/cpu_objective.log)

将来若解除门禁，训练记录需包含 loss、token-level accuracy、raw-pad CE 计数、LR、grad norm、显存、耗时及 SHA。按最低 validation CE 选一次 best，另存最终 checkpoint。四臂前先做 strict load，确认属性两输入分别变化时 logits 响应，并按同一小批已锁条件核对有效率、坍塌和性质条件响应。当前这些模型度量均未测。
