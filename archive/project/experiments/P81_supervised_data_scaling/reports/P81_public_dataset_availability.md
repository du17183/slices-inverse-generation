# P81 · 数据资产核验

源核验日期为 2026-11-27。所有可训练数按结构组口径，前两行存在包含关系，汇总时去重。

| 来源 | 原始条目 | 形成能字段 | 带隙字段 | 双属性 | 本轮可训练 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 历史 v4.0.2 mini | 2,573 | 2,573 | 2,573 | 2,573 | 1,847 个锚点 |
| CDVAE MP-20 官方快照 | 45,229，其中 train 27,136 | 45,229 | 45,229 | 45,229 | 已确认 24,522，含历史锚点 |
| MatterGPT 作者 Zenodo | 页面报告 306,533 | 实物待核 | 实物待核 | 实物待核 | 0 纳入 |
| WBM P76-R 可用保护范围 | D1 320，D3 146，共 465 个去重保护记录 | 按既有评价标签 | 本轮未核 | 本轮未核 | 0 纳入 |
| 本地 Alex 旧附件 | 280,033 行 | 0 | 原表带隙列，真实方法与结构对应未闭合 | 0 | 0 纳入 |
| 去重后有双标签、通过训练准入 | **24,522** | **24,522** | **24,522** | **24,522** | **24,522** |

MP-20 train/val/test 分别为 27,136／9,047／9,046，材料 ID 无重复且分割不交叠。CDVAE 论文数据文字数量为 45,231，本轮以三份逐字节认证的公开 CSV 快照为准。MP-20 官方页面、Git API 回执与本地 SHA256 锁一并保存。[CDVAE 官方公开文件](https://github.com/txie-93/cdvae/tree/main/data/mp_20) · [CDVAE 论文](https://arxiv.org/abs/2110.06197) · [MP-20 快照身份](../manifests/official_MP20_identity.json)。

MatterGPT Zenodo v1 页面给出 306,533 条规模与 1.3 GB 归档。官方 URL 最多 1 KiB 的范围探测返回 HTTP 403，正文 763 B。页面已核验，归档、逐行双标签、方法、版本、词表、窗口及原始划分不能确认。项目所需规模已有同源 MP-20 数据，因此本轮用本地已认证数据继续。[MatterGPT 作者 Zenodo](https://zenodo.org/records/16879675) · [HTTP 回执](../logs/zenodo_status.txt) · [HTTP 响应头](../logs/zenodo_download.headers)。

WBM 仅用作禁止重叠的受保护独立评价。Alex 本地两列旧附件欠缺材料 ID、CIF 和计算协议，且 P26 记录有同字符串不同带隙冲突。未引入二者的新标签或另外下载体量更大的结构包。当前已确认的数量足以支持四个实验规模。[WBM 范围](../../P65_evaluation_reliability_audit/p0_validation/holdout_admission.csv) · [Alex 审计](../../P26_dataset_reconstruction/data/alex_audit.json)。
