# 运行入口与身份

运行根为 @EARLY_EXPERIMENTS_ROOT@/20261120_compute-1_pgcd_amfr_p0。空目录复现需保持同一输入、复制固定配置和代码、为所有新结果选新路径。Python 读取使用 env.sh 的 PY 和 PYTHONPATH。原运行先保存用户协议、GPU 设备与进程快照、输入和 SHA，再启动冒烟。上游 SLICES Git 标签与回放使用的两个资产来源都已记账。

## AMFR

1. 读取 env.sh，CPU 启用 CUDA_VISIBLE_DEVICES 为空、SLICES_DEVICE=cpu。运行 amfr/src/stage12.py 的 manifest 和 smoke 模式。12 条均到确定的 Stage 3 入口时运行 full。三个子目录的原始 stderr、stdout 与失败证据保留。
2. 只在宿主 compute-1 物理 GPU4、预检记录的 UUID、无进程时，设置 CUDA_VISIBLE_DEVICES=4。用本地 S 和 L 包执行 python -m nequip.scripts.compile，参数为 --mode torchscript --device cuda。取编译产物 SHA。环境变量指向本次编译资产。
3. 运行 bash amfr/configs/run_stage3.sh smoke。首次默认 GPU 冒烟为 9/12，失败使初始 full 调用在 CUDA 前拒绝。按独立诊断合同，运行 bash amfr/configs/run_deterministic.sh smoke，达到 12/12 后运行同入口 full。保留首次三处偏差和所有失败端点。正式进程上限 60 分钟，计时阈值在正式结果前固定。
4. 补充 CPU 细分使用 amfr/src/profile_detail.py。同一材料序列，每个 worker 使用隔离 gfnff 工作目录。第一次补充测量因不同沙箱重复 PID 导致空输出，新入口以唯一临时目录修正，首次日志和空记录均保留。最终完整数据分支与此 CPU 辅助分析互不依赖。
5. amfr/src/summarize.py 汇总输入与阶段结果；amfr/src/deliver.py 输出 AMFR 报告、预算和判定。输出都用排他创建，避免覆盖历史。示例入口的历史目录同样不可覆盖。

## PGCD

1. CPU 先运行 pgcd/src/replay_prefix.py，冻结训练取到的秩/连通约束，再检验验证序列。pgcd/src/test_sampling.py 使用桩分布核对严格采样、随机流及错误。新五 seed 保存在 pgcd/configs/protocol.json。
2. 仅在同版本作者权重、配置、词表、官方出处、SHA 和硬件门全部满足时，用 pgcd/configs/run_gpu3.sh。参数依次为 smoke 或 formal、臂编号、作者资产锁 JSON。每次正式臂前必须存在 B0、B1、B5 的 smoke 文件。明确没有执行过该正式阶段。烟测 B0 对官方原函数校验同随机流。
3. pgcd/src/evaluate_generate.py 按臂解码并保持独立完整记录。CPU 显示为空、SLICES_DEVICE=cpu。将 SLICES_NEQUIP_MODEL_L 指向已有 CPU TorchScript OAM-L，身份见历史 configs/nequip_SHA256SUMS。主结构输出写新目录，筛前、筛后与优化收敛独立计数。本轮没有运行新生成材料的评价。
