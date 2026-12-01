# 基于 MatterGPT 与 SLICES 的晶体材料逆向生成研究

[研究总览](README.md) · [全部实验目录](docs/experiment_registry.md) · [负结果](docs/negative_results.md) · [提示词](docs/prompts/INDEX.csv) · [复现](docs/reproducibility.md)

最终系统用 **MLE + C2 + D4**。C2 按前缀状态限制合法词符、端点和 EOS，在每个固定组成条件下生成八个候选。D4 使用质量过滤和最高质量锚点，用 MaxMin 选出有几何差异的候选，再用质量顺序回退补足三个输出槽。

P115 的 104 个固定组成条件和三个冻结训练检查点提供配对证据。相对 C0+D2，C2+D4 将合理 CIF 率从 89.53% 提高至 99.79%，唯一有效结构率从 64.10% 提高至 82.16%，联合代理命中率从 69.87% 提高至 77.78%。在同一 C2 候选池内，D4 的同组成平均指纹距离提高 78.79%，去重结构数从 590 增至 656，并通过质量护栏。属性评价使用代理。结论限于冻结目标、模型和预算，跨组成泛化、DFT 验证和端到端加速未证实。

从公开仓库可执行 C2 掩码和 D4 回退的 CPU 冒烟，并从冻结候选池重放 P115 选择及统计。重新生成样本另需可合法取得的权重、部署环境和结构重构资产。归档包含历史失败、STOP 与未定结果。见[完整裁决](artifacts/final_results/P115/reports/P115_GO_STOP_Decision.md)和[许可证盘点](LICENSE_AUDIT.md)。
