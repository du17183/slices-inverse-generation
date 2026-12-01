# DFT 执行环境核查

**当前可直接提交的合规 DFT 候选数为 0。**

【已直接核查】compute-1 当前上下文可见 180 个逻辑 CPU，约 1.9 TiB 总内存、检查时约 1.4 TiB 可用。共享数据卷有充足空间，根分区仅约 2.3 GiB 可用。进程限制、物理核配额、调度授权和可独占核数未认证。Python 3.10.12，pymatgen 2025.6.14、ASE 3.29.0、LMDB 2.3.0、mp-api 0.45.13。SLICES v4.0.2 固定提交 94ef8e079b69c37138159805e3c701b8df87a5d7。 [探针](environment_probe.log)

【已直接核查】PATH 未见 vasp_std/vasp_gam/vasp_ncl、pw.x/ph.x、cp2k（含常见变体）、ABINIT、GPAW CLI 或 MPI、Slurm、PBS 和 module。检查的可见软件根没有 VASP POTCAR、QE UPF 或 CP2K GTH/BASIS 配套文件，相关环境变量未设。本地快照的 POTCAR title/hash 是元数据，无法作为赝势运行。没有试运行 DFT 程序，无软件版本可记录。VASP 实际许可证归属未核查。QE 的开源路径仍需安装、绑定完整的势族且获得授权。 [目录扫描](../audit/searched_calculation_roots.txt) · [QE 项目](https://www.quantum-espresso.org/project/manifesto/) · [VASP 获取](https://www.vasp.at/wiki/index.php/Installing_VASP.6.X.X)

【由数据推断】过往两机盘点曾发现相同缺口，本轮结论只针对 compute-1 当前上下文。后续若提供已有 CPU DFT 执行环境，先认证二进制版本/依赖与运行权限、势族全元素覆盖及 SHA、CPU 调度和工程输出，才可判断实际吞吐。 [历史两机盘点](../../../mattergen_v1/research/thesis_ch3_evidence_20261118/D_dft_feasibility.md)
