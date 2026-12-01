# P2.0 外部数据补充设计

自然几何多解的 30 组准入门未达到。本轮仅核对公开元数据，尚未读取外部结构或能量。网页访问日期 2026-11-20。

| 来源 | 版本与访问 | 许可与限制 |
| --- | --- | --- |
| Alexandria PBE 3D | 官方列出的冻结完整结构归档版本 2025.07.02。选样优先走 PBE OPTIMADE 查询。查询时另记录服务数据版本和筛选参数，在线实现版本不作为冻结数据集版本。 | 官网 CC BY 4.0，保留署名、源链接和转换说明。优先使用具有来源标识的最终结构，优化轨迹中间帧与同源重导出只用来去重。 [数据与版本](https://alexandria.icams.rub.de/datasets.html) · [PBE OPTIMADE](https://alexandria.icams.rub.de/pbe/) · [许可](https://alexandria.icams.rub.de/about.html#license) |
| Materials Project | 官方 summary API 可按化学式等字段过滤。事先固定 mp-api 版本，查询时读取服务数据库 release 并保存 material_id、任务 ID 与取回日期。本轮没有访问带凭据的 API，未确定实际版本。 | 官方文档指出 API 和开放数据受其条款约束，条款原页本次返回 403。获取时需核对所选记录许可并保存来源，核实前暂不并入。 [官方查询](https://docs.materialsproject.org/downloading-data/using-the-api/querying-data) · [版本管理](https://docs.materialsproject.org/changes/database-versions) · [开放数据条款提示](https://docs.materialsproject.org/downloading-data/aws-opendata) |

拟先从本地 GZ/同组成同 SG 搜索的真实切片中固定 6–10 个化学式/空间群层，再作元数据计数。若覆盖有可能接近 30 组，仅申请一次小规模查询，建议上限 2,000 个记录和 50 MB 响应，取先到者。保存 URL 或 API 参数、许可、源 ID、版本、拉取时间、原始 CIF 或原始结构载荷、SHA、转换日志及失败原因。单层数据低于成组要求时如实登记。

按现有固定 SLICES/EconNN 和同一个 spglib 口径重新编码，先去重相同计算谱系或轨迹，再用图证书和 StructureMatcher 检验。对似同图的非幺模胞只接收具有整数提升与站点证书的候选。与本地 CIF 的等价副本只保留同一证据族。按 G 簇与跨库来源阻隔分割。先登记测试阈值与分割规则再读取结果。未达到 30 组独立非等价真实 GZS 形状时停止概率学习准入。保持两源能量协议独立，无共同校准的能量不横向排序。本轮无任何下载落地。
