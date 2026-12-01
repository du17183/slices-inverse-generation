# compute-1 CPU DFT 环境

**已直接核查。** Ubuntu 22.04 的系统 PATH 未发现 QE、VASP、ABINIT、CP2K、GPAW 或 MPI 启动器。没有启用 VASP。系统提供 reference BLAS/LAPACK 3.10.0、FFTW 3.3.8 和 GNU Fortran runtime。硬件与盘符快照见 [host_probe.log](host_probe.log)，软件名搜索范围和权限限制见 [local_asset_scan_stderr.log](local_asset_scan_stderr.log)。未取得一份可用的授予专属 CPU 资源的队列配置。

从 Ubuntu 的现有包索引锁定版本、包长与 SHA256，下载后二次校验并用 dpkg-deb 解包到 `runtime/qe`。无需 root 包管理器写入，未执行包的安装钩子。QE 为 `6.7-2build1`，Open MPI 为 4.1.2，动态库路径、编译支持和实际启动分别由 [qe_ldd.log](qe_ldd.log)、[ompi_info.log](ompi_info.log)、[mpi_launch_probe.log](mpi_launch_probe.log) 保存。QE 进程输出确认 MPI 版及 PBE。QE 包的完整上游编译命令未在本轮重建。进程限定一个 OpenMP 线程，未做线程扩展验证。

常规沙箱拦截 MPI socket。本机回环运行经工具审批后执行，使用本地 rank、共享内存和 loopback。曾定位到 Ubuntu relocation 的 bin 别名与 MCA 搜索路径问题。修复后 MPI 和真实 Si SCF 已启动。PMIx 仍尝试读取一个系统绝对路径下不存在的压缩帮助文本，四档并行测试输出均保留该 warning 及真实退出码。PP 与所有物理输入锁在单独目录。系统未做替换或升级。

链接与复现入口：[package_lock.tsv](package_lock.tsv) · [qe_fetch.log](qe_fetch.log) · [runtime_versions.log](runtime_versions.log) · [qe_env.sh](../src/qe_env.sh) · [Ubuntu QE 软件包](https://packages.ubuntu.com/jammy/quantum-espresso)。
