# 数据身份审计

【已直接核查】固定划分为 Train 1903、Validation 238、Test 238，共 2379。官方 v4.0.2 仓库提交为 `94ef8e079b69c37138159805e3c701b8df87a5d7`。以 P4 固定清单的 SHA256 逐档核对，按 split 与 SLICES SHA 匹配 P2/P3 使用的 CSV，以 P1.5 manifest 的 representative 原始索引回查随仓库的 CIF JSON。2379 条全部匹配，逐行核验 CIF SHA、两个标签、晶胞站点数和 reduced formula。来源 CIF 文件 2383 条，P1.5 已合并 4 对匹配别名。P9 原样使用该划分。 [P4 封存清单](../../20261121_compute-1_pgcd_p4/audit/dataset_manifest.json) · [逐行身份](row_identity.json) · [数据核查源码](../src/data_audit.py) · [实测](dataset_measurements.json)

【已直接核查】3 折的原表字段包括 SLICES、formation_energy_per_atom、band_gap、crystal_system。源 CIF JSON 仅有 CIF 和两个性质，无数据库 ID、VASP 设置或计算批次。官方项目名中的 Alex-20、论文版本与本小样本的来源未建立逐结构对应。固定集合只称为 v4.0.2 随仓库小队列。 [标签出处](Property_Label_Audit.md)

【已直接核查】在所有 P0–P8 归档目录内执行了清单级 SHA256 核对。环境为 compute-1、Python 3.10.12、scikit-learn 1.7.2、pymatgen 2025.6.14。进程快照限于当前上下文可见 PID；宿主其他任务无法核查。本轮新物理后端调用、生成和全量 SLI2Cry 重建为零。 [环境](environment.txt) · [前核对](prior_hashes_before.log) · [后核对](prior_hashes_after.log)
