# P12 PBE 对照和 ALIGNN 几何敏感性

Si、NaCl、BaS 使用已存在的 P12 PBE 终态。P14 在完全一致的几何和原子序上重新取得三种势 E/F/S，并逐个核对状态 SHA。以下误差是固定 PBE 几何上的残余；三个高对称样本不能代表复杂结构。P12 未获得完整 Ag₂S₂ PBE 弛豫终态及带隙，保留在 P13 风险档案。

| PBE 几何 | 后端 | 力向量 RMSE eV/Å | 应力 RMSE GPa | 最大应力分量误差 GPa |
| --- | --- | --- | --- | --- |
| Si | MatterSim 1M | 0.000001 | 0.1511 | 0.2617 |
| NaCl | MatterSim 1M | 0.000000 | 0.0302 | 0.0523 |
| BaS | MatterSim 1M | 0.000001 | 0.2459 | 0.4259 |
| Si | MatterSim 5M | 0.000001 | 0.0293 | 0.0507 |
| NaCl | MatterSim 5M | 0.000000 | 0.0418 | 0.0724 |
| BaS | MatterSim 5M | 0.000002 | 0.3289 | 0.5697 |
| Si | NequIP OAM-S | 0.000001 | 0.0320 | 0.0554 |
| NaCl | NequIP OAM-S | 0.000000 | 0.7384 | 1.2789 |
| BaS | NequIP OAM-S | 0.000002 | 0.8974 | 1.5544 |

| 材料 | 后端 | 相对体积 % | RMSD Å | StructureMatcher |
| --- | --- | --- | --- | --- |
| Si | MatterSim 1M | 0.000 | 0.000000 | True |
| Si | MatterSim 5M | 0.000 | 0.000000 | True |
| Si | NequIP OAM-S | 0.000 | 0.000000 | True |
| NaCl | MatterSim 1M | 0.000 | 0.000000 | True |
| NaCl | MatterSim 5M | 0.000 | 0.000000 | True |
| NaCl | NequIP OAM-S | -3.435 | 0.000000 | True |
| BaS | MatterSim 1M | 0.152 | 0.000000 | True |
| BaS | MatterSim 5M | 0.301 | 0.000000 | True |
| BaS | NequIP OAM-S | -2.435 | 0.000000 | True |

上一表是 P13 已验收的终态几何配对。P14 同 PBE 几何的能量原值分别保存，跨模型不比较能量零点。形成能和 Energy Above Hull 所需同势参考态和竞争相未建立，P14 的 MatterSim 能量用途限于预筛。

| ALIGNN 几何 | 计划行 | 预测行 | 接受终态 | Δ中位 eV | \|Δ\| 中位 eV | 最大 \|Δ\| eV | 预测失败 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| input | 64 | 64 | 0 | 未得 | 未得 | 未得 | 0 |
| mattersim_1m | 64 | 62 | 53 | 0.0028 | 0.0707 | 1.5963 | 0 |
| mattersim_5m | 64 | 62 | 47 | 0.0019 | 0.0600 | 0.6048 | 0 |

ALIGNN 使用 P13 HTS 权重和折算前原始模型输出，三套几何统一转 JSON。零步同 SHA 复用同输入预测。有可导出安全端点的失败轨迹也保留预测，仅放在诊断行。变动衡量代理对几何的敏感性。没有 PBE 或其他真实标签覆盖这些 64 例。

[PBE 原始张量与能量](../audit/PBE_controls) · [ALIGNN 全部状态](../bandgap/alignn_predictions.csv) · [几何敏感性](../bandgap/geometry_sensitivity.csv) · [P13 带隙校准](../../20261121_compute-1_mattersim_p13/reports/P13_DFT_Comparison.md)
