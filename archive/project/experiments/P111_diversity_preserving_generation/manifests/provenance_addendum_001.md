# Pilot 来源技术补充

在 Pilot 或任何新前向之前核对到 P104 train 原始 CIF 绑定 MP20/P81，P26 的早期开发 CIF 与其字节哈希不同。Pilot 的训练分区、目标数量、抽样键和排除规则保持，改用 P104 声明的 P81 记录与原始 MP20 CSV 行验证 CIF SHA、材料 ID、数值标签和 SLICES SHA。Validation/Test 仍由 P26 原始 CIF 绑定。两次仅 CPU 失败完整保留。其余预注册指标和检验门槛不变。
