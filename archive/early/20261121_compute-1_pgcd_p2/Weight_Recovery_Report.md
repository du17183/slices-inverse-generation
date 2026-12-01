# 作者权重恢复

**结论【已直接核查】** 已核查的公开发布和本地资产中，没有同时认证作者来源、SLICES v4.0.2、183 个精确 token ID、415 个位置和双属性加晶系接口的 checkpoint。HF 权重可从配置排除。Zenodo 同名双目标权重仍待认证。外部来源查阅日为 2026-11-21。

| 发布位置或文件 | 来源、大小与校验 | 状态 |
|---|---|---|
| HF 的 pytorch_model.pt | 作者页面约 350 MB，发布 SHA256 为 8d0071fa7c05449273bfaf60357e2c4f9525c8b8f47e6d313856160312a72b21，资产上传记录 4475574 | 【已直接核查】公开元数据和模型代码可读，未下载 checkpoint。132/397、单栈、无晶系参数，排除。 |
| HF 配套 config.json、Voc_prior、mattergpt_wrapper.py、model.py、usage_example.py | 与 HF main 的资产历史联查。词表 130 行，包装器另加两个控制词。逐文件原始字节 SHA 未核查。 | 【已直接核查】配置和源代码用于身份审计。P1 记录可见的五个主分支提交。 |
| Zenodo 16879675 的 MatterGPT_dataset.zip | Yan Chen，v1，页面标为 Open，1.3 GB，ZIP 的公布 MD5 为 d5c65e4faca1795d0d098ed9d3988b1b。 | 【已直接核查】记录页与归档目录可读。P1 使用公开记录下载与文件 API 收到 HTTP 403。沿用原始响应，未取二进制。 |
| 同 ZIP 内 bandgap.pt、fenergy.pt | 预览分别显示约 351.9 MB、684.0 MB。成员 checksum 未核查。 | 【已直接核查】公开目录为单带隙和单形成能；不纳入双目标。 |
| 同 ZIP 内 fenergy_bandgap.pt | 预览显示约 351.9 MB，成员 checksum、state dict、训练配置和词表未核查。 | 【已直接核查】文件名和路径真实可见。【由数据推断】归档对应原 MatterGPT 132 词论文系列。仅凭同名或体积无法确认该成员身份。 |
| 同 ZIP 内 Training_dataset_alex20.csv | 预览 116.1 MB，未得成员 checksum。 | 【已直接核查】目录条目，未下载。就算取得原 CSV，也需另行核对 v4.0.2 表示和晶系标签。 |
| GitHub SLICES v4.0.2 与历史 Release | v4.0.2 标签提交 94ef8e079b69c37138159805e3c701b8df87a5d7。P1 枚举 18 个 Release，明确附带的资产为软件分发包。 | 【已直接核查】锁定源码的模型目录有 ini 和词表，缺联合权重。部分历史树超时，见 P1 原始记录。 |
| YanChen32/MatterGPT、wbnbb/SLICES-PLUS 与 SLICES-PLUS 补充归档 | 作者入口、论文数据链接和 Zenodo 14016627。后一页面显示约 6.9 MB，ZIP MD5 d5b99529de8128466edfa08b04d25eca。 | 【已直接核查】可读源码与记录未提供可认证匹配文件。补充归档的二进制内容未核查。 |
| devalab/matgpt 的 figshare 权重 | README 链接的 mat-multi.zip 涉及形成能和带隙，mat-multi-space-form.zip 涉及晶系和形成能。README 声明 SLICES 2.0.4。大小和 checksum 未核查。 | 【已直接核查】这是另一项研究发布的训练产物，沿用部分 Alex-20 数据。未找到把它认证为本轮原作者的 v4.0.2 checkpoint 的依据。 |
| P1 本地六份候选 | P1 逐个记录位置、逐文件 SHA256、JSON 词表和 tensor 结构。 | 【已直接核查】为本地训练历史。可作为训练成本证据。 |

[HF 文件与历史](https://huggingface.co/xiaohang07/MatterGPT/tree/main) · [HF 权重](https://huggingface.co/xiaohang07/MatterGPT/blob/main/pytorch_model.pt) · [HF 提交](https://huggingface.co/xiaohang07/MatterGPT/commits/main) · [Zenodo 元数据](https://zenodo.org/records/16879675) · [成员公开预览](https://zenodo.org/records/16879675/preview/MatterGPT_dataset.zip?include_deleted=0) · [SLICES Release](https://github.com/xiaohang007/SLICES/releases/tag/v4.0.2) · [MatterGPT 作者源码](https://github.com/YanChen32/MatterGPT) · [SLICES-PLUS 作者源码](https://github.com/wbnbb/SLICES-PLUS) · [补充归档](https://zenodo.org/records/14016627) · [第三方 MatGPT 资产表](https://github.com/devalab/matgpt#data-and-trained-models) · [旧论文](https://arxiv.org/pdf/2408.07608)

【已直接核查】Zenodo 官方提供[记录页下载链接](https://zenodo.org/records/16879675/files/MatterGPT_dataset.zip?download=1)及[文件 API](https://zenodo.org/api/records/16879675/files/MatterGPT_dataset.zip/content)。对作者源码和补充资料的搜索中，没有找到同一归档或 183/415 checkpoint 的另一官方发布点。范围涵盖 HF main 与历史、GitHub Release 和可读历史树、作者源码与 Zenodo 记录，使用 MatterGPT、fenergy_bandgap.pt、MatterGPT_dataset.zip、eform_bandgap、checkpoint、183、415 等名称定位。P1 已搜对应 dxl 目录、模型缓存及有限深度的主机缓存，P2 复用清单。第三方 MatGPT 页面仅作为独立项目的排除证据。公开页面与 HTTP 403 可同时出现，当前无法核查下载受阻原因。若发布端要求授权，需要由作者或记录维护者提供合法可访问路径或明确访问权限。取得文件后应先核对发布 checksum、算归档和成员 SHA256，再以 CPU 权重模式严格核对 tensor、完整词表、条件语义和配套训练提交。

[P1 本地权重](../20261121_compute-1_pgcd_p1/audit/local_weight_candidates.json) · [P1 GitHub Release API](../20261121_compute-1_pgcd_p1/audit/remote/release_all.body) · [P1 记录下载的 HTTP 响应](../20261121_compute-1_pgcd_p1/audit/remote/zenodo_range_record.headers) · [P1 文件 API 的 HTTP 响应](../20261121_compute-1_pgcd_p1/audit/remote/zenodo_range_api.headers) · [P1 完整审计](../20261121_compute-1_pgcd_p1/reports/Weight_Compatibility_Audit.md)
