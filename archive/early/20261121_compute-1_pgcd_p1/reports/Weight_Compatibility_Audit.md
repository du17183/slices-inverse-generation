# Weight Compatibility Audit

**BLOCKED。** 已核查资产中没有一份能同时证明作者来源、同一 183 项 token→ID 映射、415-token 上限和 v4.0.2 的双条件模型接口。以下网络来源访问日期为 2026-11-21。没有下载或试跑不兼容的大权重。

## 匹配合同与实际差异

| 项目 | v4.0.2，本轮沿用 P0 | xiaohang07/MatterGPT 公开文件 |
| --- | --- | --- |
| 版本 | SLICES 提交 94ef8e079b69c37138159805e3c701b8df87a5d7 | Hugging Face main 最新可见 ee83624，权重、配置与词表文件最后关联上传 4475574，2024-08-13 |
| 词表 / 位置窗口 | 183 / 415 | 132 / 397 |
| 层、注意力头、嵌入宽度 | 同目录 eform_bandgap.ini 为 8、8、256；官方训练脚本使用 8、8、512，二者都需要权重配套 | 12、12、768 |
| 条件接口 | 形成能和带隙、7 维晶系 one-hot，两个 Transformer blocks 分支，经线性层融合 | 包装器传 prop，无晶系参数；GPT 旧路径 |
| Tokenizer | 空格拆 Strategy 4，包含 SLICES-PLUS 可选群头、原子、两端点、三字符周期像移；训练使用 > 开始和 < 补齐 | Voc_prior 每行一个 token，包装器补 > 和 <、字典序排序、按空白分词。无 SLICES-PLUS 群头词表 |
| 训练身份 | 官方 shell 示例 batch36、20 epochs、lr 3.3e−4、512 维；仅为源码示例。现有本地权重的身份由本地日志确定 | 模型卡报告 Alex-20、50 epochs、lr 1e−4 与余弦退火，架构由发布的 config.json 核实 |
| 二进制 | GitHub 发布含 wheel 与 tar.gz，当前 MatterGPT 模型目录只有 ini、词表及空文件 | pytorch_model.pt，网页显示约 350 MB。发布者 SHA256 8d0071fa7c05449273bfaf60357e2c4f9525c8b8f47e6d313856160312a72b21 |

[旧配置](https://huggingface.co/xiaohang07/MatterGPT/blob/main/config.json) · [发布权重](https://huggingface.co/xiaohang07/MatterGPT/blob/main/pytorch_model.pt) · [公开词表](https://huggingface.co/xiaohang07/MatterGPT/blob/main/Voc_prior) · [Tokenizer 与条件包装](https://huggingface.co/xiaohang07/MatterGPT/blob/main/mattergpt_wrapper.py) · [历史](https://huggingface.co/xiaohang07/MatterGPT/commits/main) · [本地源配置](../../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/model/eform_bandgap.ini:2) · [官方训练脚本](../../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/5_train_eform_bandgap.sh:8) · [晶系路径](../../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/model.py:180)

从官方页面呈现的 130 行 Voc_prior，按作者 tokenizer 补两控制词，重建出 132 个映射。与当前 183 词表共有 129 项，**相同 ID 为 0 项**。例如 Si 为 105/128，ooo 为 131/174，OOO、YBO 等群头 token 在旧映射中缺失。<、> 按旧包装器分别为 38、39，当前分别为 39、40。旧 config 的 BOS/EOS 声明是 130、131，与旧包装器实际直接按词表取 ID 的机制也有差异。报告词表来自页面内容，文件原始 bytes SHA 未核查。权重 SHA 为作者网页发布值，未自行下载计算。 [映射对比](../audit/vocabulary_comparison.json) · [来源记录](../audit/hf_web_metadata.json)

## 逐候选准入

| 候选或发布路径 | 核查结果 | 判定 |
| --- | --- | --- |
| HF xiaohang07/MatterGPT main 的 pytorch_model.pt | 单个公开权重条目。五个可见主分支提交中，4475574 为模型资产上传，其余为说明或初始化。架构、位置长度、token ID、晶系接口均不匹配。 | **不兼容** |
| Chen 等作者 Zenodo 的 bandgap.pt（约 351.9 MB） | 归档可见单目标目录；论文单目标带隙的 132 词旧协议，缺少本轮的形成能与晶系接口证据。模型实际 tensor 元数据未取得。 | **不满足联合条件** |
| 同归档 fenergy.pt（约 684.0 MB） | 归档可见单目标目录；论文单形成能协议，缺少本轮的带隙与晶系接口证据。模型实际 tensor 元数据未取得。 | **不满足联合条件** |
| 同归档 fenergy_bandgap.pt（约 351.9 MB） | 两属性的作者候选确实存在。归档发布的是 MatterGPT 原论文系列，其论文词表为 132。没有该成员逐权重的 183/415、token ID 或 7 维晶系身份证明；服务器范围读取 HTTP 403，未核实该成员张量与 SHA。 | **未认证，不能运行** |
| xiaohang007/SLICES v4.0.2 及历史 Release | API 实得 18 个 Release 记录。v4.0.0–v4.0.2 显式附件均为软件包，其他所列版本无显式附件。八个版本递归树请求中五个成功，成功树的 MatterGPT 无权重文件，包含 v4.0.2；v3.2.0、v3.1.0、v2.2.0 树超时未核查。v3.1.0 发布说明把新的双路径晶系支持列为升级。 | **查到代码及配套配置** |
| 论文引用的 wbnbb/SLICES-PLUS 与 Zenodo 14016627 | API 仅 main，完整源码树 170 项，无 GitHub Release；匹配的 checkpoint 名称指向 invcryrep 的旧 M3GNet 路径，而非 183/415 MatterGPT。论文链接的 Zenodo 展示一份约 6.9 MB 的数据包，内部未取到。 | **未发现可认证候选** |
| YanChen32/MatterGPT、YuanNang/MatterGPT | 核查可用 HEAD 递归索引，在 MatterGPT 路径下未发现相符的权重文件。后者的发布者身份没有作为作者证据。 | **未发现可认证候选** |
| 本地 P0、P1.5 与 P1.6 历史六份生成权重 | 逐份计算本地文件 SHA、配置 SHA、词表映射和 CPU tensor 形状。均为本地训练、183×512 token embedding、415×512 位置维度、7 维晶系输入。历史 HTS bandgap 文件另为评价器。 | **本地历史，可审计；作者门不符** |

[Zenodo 归档预览及三份权重](https://zenodo.org/records/16879675/preview/MatterGPT_dataset.zip?include_deleted=0) · [原论文 132 词与条件](https://arxiv.org/pdf/2408.07608) · [SLICES-PLUS 论文数据出处](https://arxiv.org/html/2410.22828v1) · [作者代码](https://github.com/wbnbb/SLICES-PLUS) · [小型数据归档](https://zenodo.org/records/14016627) · [v3.1.0 升级说明](https://github.com/xiaohang007/SLICES/releases/tag/v3.1.0) · [v4.0.2 Release API](../audit/remote/release_v402.body) · [本地逐权重结果](../audit/local_weight_candidates.json)

检索范围覆盖 dxl 的 SLICES/P0–P1.7 结果、upstream、dxl/model_cache、@LOCAL_PATH@/.cache/huggingface、/home 有限深度，检查 MatterGPT、clean.pt、pytorch_model.pt、eform_bandgap、.ckpt、.safetensors 与 ZIP。Hugging Face API 和 Demo 树从宿主机超时，主分支文件及可见历史由官方网页核查。归档首次范围请求的命令参数报错，改正后对三路径均得到 HTTP 403。结论仅覆盖查到的公开发布与本地路径。 [网络尝试与结果](../audit/remote/fetch_status.tsv) · [历史树状态](../audit/remote/github_history_status.tsv) · [论文仓库状态](../audit/remote/paper_sources_status.tsv) · [正确 Range 状态](../audit/remote/zenodo_range_corrected_status.tsv)

缺失资产是作者发布的相符 checkpoint 或可信官方路径、对应模型配置、完整 token→ID 表以及训练任务和晶系接口身份。得到这些后才做 SHA、CPU strict load 和逐 token 冒烟。仅有能载入的 state_dict，或本地训练的同词表文件，均不能封闭该来源与语义门。
