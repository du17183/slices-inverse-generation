# 双目标条件接口审计

| 检查项 | HF 公开旧双目标配置 | v4.0.2 原生接口 | Zenodo fenergy_bandgap.pt |
|---|---|---|---|
| 结构 | 【已直接核查】GPT 单栈，12 层、12 头、768 隐维 | 【已直接核查】双栈，各 8 层、8 头，INI 为 256、训练脚本为 512 | 未核查张量或配套配置 |
| 属性维度 | 【已直接核查】num_props=2，Linear(2,768) | 【已直接核查】Linear(2,d)；另需 Linear(7,d) 晶系 | 名称与公开目录是双目标线索，不能确定接口 |
| 输入语义及顺序 | 【已直接核查】发布示例按照形成能后带隙，并传形状 [B,1,2]。没有 sym 参数。 | 【已直接核查】train.py 按命令中的列顺序取原值，脚本 1、2 对应 formation_energy_per_atom、band_gap。dataset 产生 [B,2] 与 [B,7]。按 triclinic、monoclinic、orthorhombic、tetragonal、trigonal、hexagonal、cubic 编码。 | 顺序、是否归一化、晶系分支未核查 |
| 条件注入 | 【已直接核查】类型 ID 0 的属性 token 放在序列开头，去该位置 logits。 | 【已直接核查】属性放入第一栈，类型 ID 0。晶系放入第二栈，类型 ID 2。两栈逐位置拼接，经 Linear(2d,d) 和 LayerNorm，再去前置位置。 | 未核查 |
| 输出层 | 【已直接核查】无 bias、未绑定的 132 类 head | 【已直接核查】无 bias、未绑定的 183 类 head | 未核查 |
| 训练身份 | 【已直接核查】模型卡报告 Alex-20、50 轮及初始 lr 1e−4。源码提供 AdamW，未取得该权重的实际训练日志。 | 【已直接核查】公开 512 宽示例 batch36、20 轮、lr 3.3e−4。历史本地训练独立记录，部署时需锁真实使用的 checkpoint 和配置。 | 未取得该成员的训练日志、标签表和配置 |

[HF config](https://huggingface.co/xiaohang07/MatterGPT/blob/main/config.json) · [HF 模型卡](https://huggingface.co/xiaohang07/MatterGPT) · [HF 用法](https://huggingface.co/xiaohang07/MatterGPT/blob/main/usage_example.py) · [HF forward](https://huggingface.co/xiaohang07/MatterGPT/blob/main/model.py#L374) · [v4 训练脚本](../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/5_train_eform_bandgap.sh#L8) · [v4 列读取:68](../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/train.py#L68) · [v4 晶系映射:30](../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/dataset.py#L30) · [v4 融合:269](../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/model.py#L269)

**准入结论** 未认证 Zenodo 双目标二进制，两个单目标成员也不能补位。未来作者资产需同时给出 SHA、精确词表、位置长度、属性单位/顺序、晶系映射、训练配置和源码。CPU strict load 是必要条件。还需在不做采样的小输入上检查 tensor 形状、形成能与带隙两个输入轴以及晶系 one-hot 走各自的已锁路径。两种属性顺序的解释不能从输出层形状反推。
