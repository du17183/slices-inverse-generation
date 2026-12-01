# P26 数据来源

核查日期为 2026-11-22（Asia/Shanghai）。[逐文件登记表](P26_data_provenance.csv) 记录唯一 Dataset ID、来源 URL、版本、字段、大小、SHA256、采集凭证及 CIF 是否可追溯。只有本轮 HTTP 回执的采集时间可查。旧 Git 文件本地 mtime 已单列，历史下载时刻未核查。[Git 快照](../data/local_git_commits.json)

| 来源 | 本轮核查 | 可用范围 |
| --- | --- | --- |
| SLICES v2.0.0 和 YuanNang MatterGPT fork 的旧 Alex 压缩包 | 【已直接核查】两份压缩包 SHA256 相同。解包表 76,649,321 字节，280,033 行，只有 SLICES 与带隙。 | 缺源 ID、CIF、形成能、计算记录和作者划分。属于旧版公开派生表，无法证明是 2025 完整归档的逐条投影。 |
| Zenodo v1（2025-08-15） | 【已直接核查】公开页面列 MatterGPT_dataset.zip、1.3 GB 和 MD5 d5c65e4faca1795d0d098ed9d3988b1b。执行主机的记录、记录 API、预览、下载、文件内容均返回 HTTP 403。 | **BLOCKED**。完整成员、作者划分、CIF 关联和 SHA256 未取得。先前 116.1 MB 的公开成员记录仅为历史元数据。 |
| MatGPT 官方仓库 | 【已直接核查】README 指向 Figshare 的 Training_dataset_alex20_with_encoding.csv，列举 SLICES、形成能、间接带隙、晶系编码和 CIF。DOI 跳转及页面返回 HTTP 202、空正文，文件列表 API HTTP 403。 | **BLOCKED**。下载文件、SHA、实际行数、方法和与作者划分的关系均未核查。 |
| 官方 SLICES Git 的 MP-20 | 【已直接核查】train／val／test 实际 27,136／9,047／9,046 行，共 45,229 个不同材料 ID，三个文件与 MatterGPT fork 对应文件逐一字节一致。CDVAE 公开说明称 45,231，本报告按实际快照行数。 | 有 CIF、形成能、带隙、空间群和 hull 字段，逐标签任务、理论近似和修正未随文件提供。 |
| v4.0.2 mini 与冻结开发数据 | 【已直接核查】mini 2,573 行。对 2,383 个处理过的 CIF，利用冻结标签定位候选，再做双向匹配。每个各匹配一个 mini 条目，均可凭源 ID 和 CIF SHA 直连 MP-20 原文件。 | 冻结去重后 A 有 2,379 结构。原始结构 ID 已恢复，形成能和带隙的单独 DFT task ID 未认证。 |

作者 HF 模型卡的 280,033 个结构、本地的 280,033 行及 265,616 个唯一字符串、2025 归档说明的 306,533 个结构须按各自口径报告。当前证据不足以将这些计数等同。[作者 HF](https://huggingface.co/xiaohang07/MatterGPT) · [论文 v1](https://arxiv.org/abs/2408.07608v1) · [Zenodo v1](https://zenodo.org/records/16879675) · [SLICES](https://github.com/xiaohang007/SLICES) · [MatterGPT fork](https://github.com/YuanNang/MatterGPT) · [CDVAE MP-20](https://github.com/txie-93/cdvae/tree/main/data/mp_20) · [MatGPT README](https://github.com/devalab/matgpt#data-and-trained-models) · [Figshare](https://doi.org/10.6084/m9.figshare.34330655)

本地检索覆盖本项目 data、repositories、experiments 及 @WORKSPACE@，文件名使用 *alex20*、*Alex-20*、*MatterGPT_dataset*，另核对历史归档及 MP-20/Alex-MP 候选。未取得作者完整 ZIP 或 MatGPT 目标成员。四份历史 MatterGen 工作区的同名 alex_mp_20.zip 各为 134 字节 Git LFS 指针，mp_20.zip 为 133 字节指针，未纳入数据。[本地检索](../logs/local_author_asset_search.txt) · [Git LFS 探针](../logs/local_mattergen_archive_metadata.txt) · [HTTP 状态、日期与原始回执](../logs/remote/)

## 独立重建

**优先核验固定版本 Alexandria 3D PBE。** 【已直接核查】官方有 CC BY 4.0 声明、公开 API 和 2025.07.02 发布目录。相同联合窗口的公开 API 返回 64 个稳定 ID、更新时间、晶胞和坐标，全部带形成能、带隙及一致的 PBE XC 字段。64 个 CIF 转写均通过双向回读，44 个通过 183／415 编码和原生图检查，在本轮 A/B 结构口径下无匹配。API 还有下一页。分页元数据里的总站数量不能作为目标窗总量。固定分片取得 2,637,562／61,598,440 字节，180 秒超时，保留为 .partial，未计入数据。API 快照与固定发行成员身份尚未逐条闭合。[官方数据](https://alexandria.icams.rub.de/datasets.html) · [许可](https://alexandria.icams.rub.de/about.html#license) · [固定版本索引](https://alexandria.icams.rub.de/data/pbe/2025.07.02/) · [实测数据](../data/alexandria_pbe_proof.csv) · [重叠探针](../data/alexandria_against_local.csv)

未来先锁发行日期与上游校验和，再以 immutable_id 将 API 样本与固定版交叉映射。逐条保存结构 ID、源结构哈希、计算输入与任务、XC、PAW/赝势家族、收敛与磁性口径、能量组成参考／修正、直接或间接带隙定义和版本。多个计算记录按预注册的同理论、已收敛、同版本规则选一条，歧义隔离。两个属性必须来自同一已声明的兼容来源。固定 PBE 队列与旧 MP-20 分别报告，完整重查结构等价组及留出后才可训练。

**备选为授权的 Materials Project API。** 【已直接核查】heartbeat HTTP 200，无令牌的材料 summary 请求 HTTP 401。使用官方 key 取 material_id／structure／origins，通过 thermo 指定热力学类型、基准和修正，通过 electronic_structure 定位带隙，再追到 tasks 和数据库版本。summary 的优选值不能保证两个属性共享理论口径。本轮未发带认证请求，实际规模和 task 字段完整性待核查。[API 使用](https://docs.materialsproject.org/downloading-data/using-the-api/getting-started) · [官方查询示例](https://docs.materialsproject.org/downloading-data/using-the-api/examples) · [数据库版本](https://docs.materialsproject.org/changes/database-versions)
