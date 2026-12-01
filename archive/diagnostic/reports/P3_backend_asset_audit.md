# P3 解码资产｜PASS

官方 CPU auto 路径选用 NequIP OAM-S 0.1 做 BFGS 弛豫，OAM-L 0.1 做最后一次能量计算。两个权重的发行 MD5 与本地下载一致。S 由原生下载器获取，L 取公开镜像并对照官方摘要。包和 TorchScript CPU 产物的 SHA256 见 `configs/nequip_SHA256SUMS`。官方记录 [NequIP & Allegro Foundation Potentials](https://zenodo.org/records/18775904)。

compute-2 最初的 HEAD 请求返回 403，原生权重准备记录连接超时后成功下载，两个模型均已加载。CPU NequIP 版本 0.17.1。官方准备命令的 Si 力、应力及能量健全性检查通过，示例 NaCl (CsCl 原型) 弛豫正常返回。原生 GFN-FF 的甲烷拓扑与 Na3MnCoNiO6 参考回归均通过。见 `logs/nequip_prepare.log` 和 `logs/nequip_l_compile.log`。

诊断保留官方 econnn、默认 BFGS、原本的边去重和几何计算。势能、几何和拓扑来自机器学习势与结构分析。没有运行电子结构计算。
