# 实验入口与产物

本实验 ID 为 SL-MGPT-BASE-20261120。固定 upstream、初始环境、原始训练数据与权重见本目录校验清单。脚本的训练、生成和解码均使用项目新目录。重现时分配新的运行目录，保持 checkpoint 与下方固定配置。

- GPU 烟测与正式阶段的真实调用见 `scripts/run_gpu_baseline.sh`，只在 compute-2 GPU0 执行。原生训练入口参数和时间保存在 `results/baseline/{smoke_train,formal_train}/time.txt`。值守、资源和 GPU 进程日志见 `logs/gpu0_*.log`。
- 生成独立入口 `scripts/sample_raw.py`，指定 checkpoint 与空输出目录。最佳权重相邻的 .ini 和词表必需。固定取样目标、晶系和种子在该脚本和产生的账本中。
- CPU 资产准备按 `scripts/project_env.sh` 隔离缓存。 `CUDA_VISIBLE_DEVICES='' SLICES_DEVICE=cpu`，以 `python -m slices.relax_backends --prepare` 验证原生模型。官方 S 和 L 的源包、编译载体按 `configs/nequip_SHA256SUMS` 固定。
- `scripts/launch_diagnostics.sh` 计算生成诊断及冻结 Pilot。 `scripts/run_decode.sh auto 8` 串行跑 Pilot、检查、全量和报告。CPU 8 个 worker 各单线程进行原生周期图、GFN-FF 和 NequIP 运算。正式账本通过原 ID 复用 Pilot。
- `scripts/structure_novelty.py` 比较端点与仓库 CIF；`scripts/preference_evidence.py` 统计可比较的质量端点，均只读取既有输出。

HTS 带隙诊断使用既有 CPU Env-A 和本项目隔离的 HOME。原始 ZIP 的 Git blob 为 8db851b87c1f84330d96bb52caedc49d2cbfc742。执行 `extract_official_bandgap_state.py` 后，以观察到的 SHA 通过 `bandgap_proxy.py` 严格加载 CPU 张量。两个结果文件保留首次 API 不兼容与修复后输出。身份见 `bandgap_SHA256SUMS`。
