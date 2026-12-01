# P2.3 复现步骤

在 compute-2 的同一父项目下复制本阶段配置和源码到一个空的新目录，并创建 logs 与 results/p23。CUDA 始终关闭。上游 SLICES commit 与固定本地 CPU 模型、P2.0–P2.2 资产路径和 SHA 检查见 env.sh、run.sh、input.sha256。无网络、训练、新生成、弛豫和 DFT。

1. `bash configs/run.sh calibrate_certificates`。核对新队列、输出校准表 SHA、读验证与留出。
2. `bash configs/run.sh native_updates`。使用固定位点周期镜像，按 U0–U4 实验。当前代码已修补 4 Å 诊断壳之外的读出。原始故障和仅一例校正的复核程序在旧目录，干净复现无需重跑修复。
3. C4 gate 通过才核对 `sha256sum -c configs/routing_contract.sha256` 并运行 `bash configs/run.sh route`。
4. `bash configs/run.sh analyze_and_verify`。它读回 CIF，验算冲突及检查每臂实际预算，输出交付回执。所有实测结果另存，不修改任何历史资产。

有界同构搜索可能因执行时差而留未知。处理不同运行的输出时保留该状态，避免填充。CIF 写出程序可能重排站点或修正文本表示，重新提图与整数证书才决定几何身份。根 SHA 清单覆盖冻结输入记录、报告、源码、数据和日志，不含可重建 runtime 缓存。
