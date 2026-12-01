# P2.4 复现步骤

在 compute-2 的同一父目录复制配置和源码到空目录，创建 `logs` 和 `results/p24/C4_identity`，原样复制已冻结的 P2.3 C4 身份表、数据选样与参数文件。运行所用上游与依赖由 `env.sh` 和 `run.sh` 固定。CPU 专用路径关闭 CUDA，只加载现有 OAM 模型 CPU 单点。

1. 核对 `sha256sum --check configs/C4_version.sha256`。执行 `bash configs/run.sh tiered_certificates pilot`，通过后执行 `bash configs/run.sh tiered_certificates all`。五轮真实阶段计时使用冻结顺序。
2. 执行 `bash configs/run.sh local_proposals focus`。工程门后执行 `bash configs/run.sh local_proposals positive`，再执行 `bash configs/run.sh local_proposals stratified`。每个输入冻结实际 Cartesian 位移，候选的图验证由原生提图完成。
3. 执行 `bash configs/run.sh analyze_and_verify_p24` 复核已保存的判定、图证书和配对输出。联合实验必须由门文件显示 A/B 均过才有资格，本轮条件未满足。

程序会拒绝同一新结果文件重写。需复现时使用新的输出目录。C0/C1/C2/C3 计时为同主机的实际 worker 时钟求和，即使被共同复用的 UNKNOWN 续搜也没有重复收费。历史原生全 SLI2Cry 结果与新固定胞预算不混用。SHA 清单覆盖产物、源码、配置与日志，可重建 runtime 缓存另置。

首轮离线汇总在读取最短距旧列名时中断，日志保留在 `logs/analysis_attempt01_CPU.log`，已生成的中间汇总存入 `results/p24/analysis_attempt01/`。随后仅修正汇总代码的列名映射，对既有端点重新生成和核验报表。证书计时、候选搜索及端点原始文件未重跑。
