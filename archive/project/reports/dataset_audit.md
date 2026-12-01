# 数据、划分和结构级泄漏

**工程开发数据 PASS。完全匹配论文的联合 Alex-20 数据包 BLOCKED。**

| 数据身份 | 实测内容 | 状态 |
| --- | --- | --- |
| MatterGPT 作者 Zenodo v1 | 发布页列 1.3 GB ZIP，MD5 `d5c65e4faca1795d0d098ed9d3988b1b`。目录含 116.1 MB 的 `Training_dataset_alex20.csv`、任务权重和图表材料 | 下载与公开 File API 均返回 403。未认证完整 CSV 列、CIF 映射和作者划分 |
| 论文时代 SLICES 与 MatterGPT fork 自带的 Alex 带隙文件 | 两个 Git 树的 tar.xz SHA 相同。解压 76,649,321 字节，280,033 行均为 SLICES、带隙两列 | 265,616 个精确字符串，额外重复 14,417 行。无 CIF、形成能、结构 ID 和 split |
| v4.0.2 仓库开发数据 | 2,383 个 CIF、2,383 条配对序列，带形成能、带隙、晶系。原 train 1,906、val 477 原样保留 | CPU 重查结构匹配与分组，通过开发运行 |

[作者数据](https://zenodo.org/records/16879675) · [发布 ZIP 目录](https://zenodo.org/records/16879675/preview/MatterGPT_dataset.zip?include_deleted=0) · [Alex 单列来源 SHA](../data/metadata/alex_subset_archives.sha256) · [Alex 字段及分位数](../data/metadata/alex_bandgap_asset.json) · [取数失败回执](../logs/remote/zenodo_api_content.status)

## 有结构身份的 v4 开发划分

2,383 个结构全部可解析，源 CIF 原文互异。先按约化组成生成 43 个结构配对，用 pymatgen StructureMatcher 的 `ltol=.2, stol=.3, angle_tol=5°` 核对，得到 4 对等价结构。原开发 train/val 的 CIF 1806、1999 跨组等价。冻结划分将 2,379 个结构组按固定规则保留代表后得到 1,903 train、238 val、238 test。当前按结构匹配口径跨组为 0。按完整 SLICES 精确重复额外核查，跨划分为 0。结构对通过同一几何与容差定义识别，未覆盖任意尺度的近重复。

53 个组沿用 P1.5 的训练优先分配以覆盖词符。该规则使词表支持提前可知，但各模型依然共用同一个既定划分，训练依据为 train。数据表的测试 CIF 完全保留，测试 CE 在各运行最佳验证权重选定后计算。A 检查使用固定种子抽取 100 条，全部通过原始序列、属性、晶系、首个 EOS 及尾部 PAD 核对。

| 划分 | 晶体代表 | 零带隙数 | 词表／最大窗口 |
| --- | ---: | ---: | --- |
| train | 1,903 | 1,223 | 183／415 |
| val | 238 | 133 | 183／415 |
| test | 238 | 150 | 183／415 |

86 种元素的覆盖频数、序列长度、形成能与带隙的分位数保留在下表数据。缺失标签与 CIF 解析失败都是 0。无 CIF 的旧 Alex 文件仅报告字符串重复。它的隐藏等价组需要真实结构映射才能认证，不能从相同文本计数推定唯一结构规模。

[结构 Group ID 表](../data/metadata/structure_groups.csv) · [全量数值统计](../data/metadata/dataset_audit.json) · [分组清单](../data/splits/split_manifest_v2.json) · [原始与开发划分 SHA](../configs/inputs.sha256)
