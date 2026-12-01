# P28 评价器身份

FUDGE 的 GRU 直接拟合晶体数据库快照标签，在线输入只有序列前缀。冻结 P0 OAM-L 从最终重构三维晶体计算形成能，FUDGE 的判别器没有使用 P0 标签或 P0 终点来拟合。P0 可作为 FUDGE Pilot 的不同模型评价器。来源数据库潜在相关，性质结论仍为代理。

MBR 的属性选择若使用 P0，终点需要不同模型确认。CHGNet 独立验证门为 MBR 设计，不把其失效传播到 FUDGE。FUDGE GPU 入口开发稿曾把 MBR 的 CHGNet 守卫共用于 FUDGE，纠正为适用各自依赖。阈值 JSON、FUDGE 的主要 alpha 和评价阈值均保持原先 SHA。结果只支持各自 Pilot 的判定，P0 与最终生成的分布差异必须保留。
