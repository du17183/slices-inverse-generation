# SLI2Cry 原生配对回放

【已直接核查】真实 SLICES v4.0.2 modified GFN-FF → 非重心嵌入 Stage 2 在 61 样本中成功 60 个。原生 Stage 2 异常 `cif_1417`，`tobascco_net.py:get_metric_tensor` 内部出现 `None * float`。原有失败保留。初次还遇到两条 CIFReader 把近有理值吸附导致坐标回读误差，两条以相同输入和随机种子重新采样几何，使用 `frac_tolerance=0` 的独立输出读取验证。未改程序内部优化目标，也未替换样本。对应最终误差约 4.67e−9 与 4.95e−9，原读取误差约 8.13e−7 与 1.61e−6。最终 Stage 2 与参考双向 StructureMatcher 50/60。

另外按冻结规则在七个训练结构实际执行 Stage 3，全部 BFGS 收敛、有合理几何、通过双向 StructureMatcher；形态提取的 Stage 2 图保留 6/7。势为 P46 认证的 NequIP OAM-S+L。每条 0.48–47.33 秒含进程首次加载，不能直接与稳态采样耗时比较。该小队列与 Stage 2 的 61 行不是同一个指标分母。

[初次结果](../data_audit/stage2_results.json) · [最终逐样本](../data_audit/stage2_results_v2.json) · [回读证据](../logs/cif_roundtrip_diagnostics.log) · [完整 B0](../data_audit/stage3_results.json)
