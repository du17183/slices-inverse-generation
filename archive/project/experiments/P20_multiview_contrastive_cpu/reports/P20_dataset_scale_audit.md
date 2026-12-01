# P20 数据规模与 Alex-20 可得性

【已直接核查】开发划分有 1,903 训练、238 验证、238 测试 Group ID。对训练与验证重新读取 CIF、SLICES 和标签，独立重查同约化化学式的几何配对。测试文件只核对行数、SHA256 与既有封存统计，未在 P20 提取特征或选设定。

| 原始来源或冻结划分 | 晶体组 | 独立 SLICES 字符串 | 对齐 CIF | 形成能／带隙／两者都有 |
| --- | ---: | ---: | ---: | --- |
| 原始开发数据 | 2,379 个结构组 | 2,383 | 2,383 个 CIF 原文 | 2,383／2,383／2,383 |
| train | 1,903 | 1,903 | 1,903 | 1,903／1,903／1,903，三项 100% |
| val | 238 | 238 | 238 | 238／238／238，三项 100% |
| test（冻结汇总） | 238 | 238 | 238 | 238／238／238，三项 100% |

四组原始 CIF 等价对已在冻结划分合并，结构号为 [122,1401]、[919,1840]、[1436,2248]、[1806,1999]，以机器表为准。开发划分重新比较 **32 个同约化化学式的晶体对**，双向 StructureMatcher 匹配数为 0，完全相同的 SLICES 跨 Group ID 计 0。2,290,870 个开发晶体对的元素集合 Jaccard 均值为 0.03485，9,333 对至少 0.5，229 对元素集合相同。Jaccard 只描述组成相似，不能充当三维相似。几何查询限于元素和比例兼容的配对，32 个配对单独保存。

[数据复核与全元素分布](../data/scale_audit.json) · [结构身份清单](../../../data/metadata/structure_groups.csv) · [历史数据审计](../../../reports/dataset_audit.md)

## 标签稀疏处

| 标签支持 | Train | Val |
| --- | ---: | ---: |
| 零带隙 | 1,223/1,903（64.27%） | 133/238（55.88%） |
| 带隙非零 | 680 | 105 |
| 带隙范围 eV | 0–16.5964，非零中位数 1.78275 | 0–5.9275，非零中位数 1.8948 |
| 形成能范围 eV/atom | −4.30361 至 +0.07531，中位数 −0.78722 | −4.23502 至 +0.05005，中位数 −0.97539 |
| 正文长度，最小／中位／P95／最大 | 22／126／282／414 | 29／132／262.2／381 |
| 约化式总数／仅一组代表的约化式 | 1,874／1,846 | 238／238 |

| 距 P14 形成能 −1.0 及带隙 2.0 的双阈值 | Train 形成能／带隙／联合 | Val 形成能／带隙／联合 |
| --- | ---: | ---: |
| ±0.10（两个属性各自单位） | 92／25／4 | 11／6／1 |
| ±0.20 | 191／49／10 | 28／12／2 |
| ±0.35（冻结代理命中带宽，用于训练标签覆盖诊断） | 373／91／19 | 46／19／6 |
| ±0.50 | 598／136／33 | 72／23／7 |

训练联合 ±0.35 的 19 个组只有 18 种约化式。七晶系按三斜、单斜、正交、四方、三方、六方、立方顺序，train 为 **95、280、390、299、186、186、467**，val 为 **7、45、45、42、27、18、54**。逐元素、约化式、元素集合分布和目标邻域的分晶系计数见 JSON。

【由数据推断】当前数据能支持工程验证、结构规则消融和小型冻结表示研究。联合目标附近的独立结构少，零带隙集中且约化式几乎全为单例，会削弱条件曲线的辨识和同组成结构泛化的可检验性。字符串变体复用已有标签，不会增加独立化学组成、晶体或性质覆盖。P14 的联合端点代理双命中三个种子仅 1/100、3/100、3/100，给高自由度深模型创新的证据有限。可用数据的规模瓶颈主要是独立结构与目标邻域覆盖。 [固定基线](../../../reports/baseline_report.md)

## Alex-20 恢复结果

【已直接核查】2026-11-22 检查 Zenodo v1，公开记录列出 1.3 GB ZIP、MD5 `d5c65e4faca1795d0d098ed9d3988b1b` 和 116.1 MB 的 `Training_dataset_alex20.csv`。ZIP、文件 API、记录 API 均在本项目执行主机返回 403。本地未取得文件字节，未能认证成员真实 schema、CIF 映射和划分。网站写明本机网络请求受限，历史和本次回执分别留存。 [Zenodo 发布页](https://zenodo.org/records/16879675) · [公开成员目录](https://zenodo.org/records/16879675/preview/MatterGPT_dataset.zip?include_deleted=0) · [本次回执](../logs/public_assets/)

【已直接核查】作者 GitHub 数据目录、本地固定源及作者发布的旧版 Git 数据保留同一个两列文件。旧文件 校验信息 从本项目已有归档重新计算，280,033 条可读 SLICES–带隙行含 265,616 个完全不同字符串，14,417 条为超出唯一文本数的重复行。该文件没有源结构 ID、CIF、形成能、原始分组。HF 模型卡有关 280,033 的表述和另一作者发布描述中 306,533 的口径需要按版本分开认证。 [作者 GitHub](https://github.com/YanChen32/MatterGPT/tree/main/data) · [本次字节、SHA 与凭证检查](../data/alex_and_mp_assets.json) · [HF 模型卡](https://huggingface.co/xiaohang07/MatterGPT/blob/main/README.md) · [论文 v1](https://arxiv.org/abs/2408.07608v1)

【已直接核查】MatGPT 作者 README 列出 Alex 派生增强文件 `Training_dataset_alex20_with_encoding.csv` 并声明包含 SLICES、e_form、band_gap_ind、crystal_system_encoded 和 CIF。Figshare DOI 请求返回 202 且没有内容，公开 API 返回 403。它是最接近的公开候选，当前尚不能证明每行、版本以及训练划分同原包。[MatGPT 作者 README](https://github.com/devalab/matgpt#data-and-trained-models) · [Figshare](https://doi.org/10.6084/m9.figshare.34330655)

【无法核查】未认证能够从当前执行主机读取的完整公开镜像。本地查找覆盖项目数据目录、`dxl/experiments` 与 `dxl/slices_baseline_diagnostic_20261120`，关键词 alex、Training_dataset、MatterGPT_dataset。MP 常用环境变量与 pymatgen 用户配置中未确认有可用凭证，未发认证请求，也未通过配方做关联。即使日后可访问，MP 材料 ID 与 Alexandria 样本 ID 要通过来源 ID、结构匹配及属性计算版本建立关系。 [MP API 文档](https://docs.materialsproject.org/downloading-data/using-the-api/getting-started)

【由数据推断】合适的备选顺序是作者提供原始数据和清单、可访问的 MatGPT 派生表并按结构重新分组、带稳定源 ID 的公开 Alexandria DFT 记录重新编码。CDVAE/DiffCSP MP‑20 可作为独立结构数据集做跨来源诊断，加入前须审核 CIF、标签字段和来源口径。任何第三种路线应单独命名数据版本、记录哈希、冻结新分组并排除已有验证结构。 [Alexandria](https://alexandria.icams.rub.de/) · [CDVAE MP‑20 文件](https://github.com/txie-93/cdvae/tree/main/data/mp_20) · [DiffCSP](https://github.com/jiaor17/DiffCSP)

**完整作者 Alex-20 仍 BLOCKED。**
