# 实际接触范围

【已直接核查】 本地 Frozen 起点是本项目训练的 P14 v4.0.2 eform Seed42 至 P17 M1。P17 配置与 P14 来源记录的 base weight SHA 和 split SHA 一致。P63/P64 核对到 P17 权重身份并复用 P27 锁定的监督子集。覆盖指旧库与相应可核实训练结构的结构类交集，计算仅涵盖能复查的组成和 CIF。[provenance.json](../../baseline_eform_seed42/provenance.json) · [config.json](../../P17_cross_attention/runs/eform/42/M1/config.json) · [input_lock.json](../../P63_eml_multiseed_mechanism_attribution/manifests/input_lock.json)

| 谱系 | 可核实结构 | 旧库覆盖 | 覆盖率 |
| --- | --- | --- | --- |
| Local Frozen/P17/P64 | 1903 | 1903 | 100.00% |
| P46/P63 K2 and EML/P64 fusion | 1903 | 1903 | 100.00% |
| P27 external pretrain and local fine-tuning | 23583 | 1903 | 8.07% |
| P60 external MDLM and conditional fine-tuning | 23583 | 1903 | 8.07% |

【未核查】 公开作者 MatterGPT 完整预训练语料的规模和逐结构清单未得到认证，完整覆盖比例 UNKNOWN。23,583 是项目跨谱系可核实并集。对 P64 比较这属于更广历史库敏感性，不作为其实际训练暴露范围。[exposure_summary.json](../reference_library/exposure_summary.json)
