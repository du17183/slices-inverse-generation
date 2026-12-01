# P76-X 实现与执行前验证

## CPU 合同

冻结 P76-R CPU 回归 16/16 通过，日志见 [CPU_regression.log](../logs/CPU_regression.log)。用同一 MatterGPT 主干做两次训练视图。正向使用属性和晶系，反向仅输入完整 SLICES，读取末尾上下文后预测属性。移除反向项时，主干前向与 RNG 契约通过。测试还覆盖右侧 padding、缺失标签掩码、零带隙、权重读取、未来 Token 因果性与条件泄漏。

P46 训练带是相同的 2,000×32 索引序列。训练 1,847 个、验证 238 个独立条目，标签标准化仅用训练集。核对发现 `cif_2114` 的完整 BOS/EOS 序列长 416，超过 415-token 反向输入契约。保留它正向自然目标的全部监督，在 BSP 和 Shuffled 同步排除其反向项。Shuffled 对当前训练批可用标签做无固定点映射，在保留边际属性分布的同时打断结构与标签对应。固定训练、验证身份见 [train_data_identity.json](../manifests/train_data_identity.json)。

## GPU 实际冒烟

- 四臂真实前后向和优化器更新通过。有限性、梯度范数、CUDA event 时间与峰值显存见 [benchmark.json](../training/benchmark.json)。
- 冻结初始化下的 BSP 冒烟 checkpoint Strict Load 后反向预测逐位一致。替换正向属性与晶系嵌入的权重对反向结果逐位无影响。测试逻辑见 [trainx.py](../src/trainx.py)。
- 原始 KV 前向与完整前缀前向用同一因果 mask，锁定的 20 条实际 C2 解码前通过误差上限 0.0001 的核验。20 条端点用约 6 秒 GPU 生成。
- 冻结 P14 的 20 条端点重构冒烟中 19 条合理，1 条重构失败。第一次 CPU 试运行因 Python 路径导入同名模块而退出，保留 `recon_bench_first.log`。只修正新入口的导入顺序，复试通过，[CPU 计时收据](../reconstruction/benchmark_receipt.json)保留完整分母。

## 资源变更

compute-1 的 GPU3 处于独占进程模式，真正前后向冒烟在授权共享的 GPU2 完成。用户另批准 compute-2 的 5、6 卡训练后，逐卡记录设备身份并核验远端 Torch 2.9.0+cu128、同一训练数据与源码锁。A3 BSP 和 A4 BSP-Shuffled 分别在远端 5、6 号卡独立训练。A1 已在 GPU2 跑完，A2 由自有串行训练进程移交，从已保存 AdamW 和 RNG 断点在同一 GPU2 继续。A2 事件日志记录了未持久化步骤的重复尝试，汇总依末次落盘训练状态，物理 GPU 占用全部计费。迁移仅改变部署与墙钟估计。推理和诊断留在原授权 compute-1。详见 [并行租约](../configs/parallel_leases.json)、[交接记录](../logs/resource_split_transition.log)及 [远端环境](../logs/compute-2_environment.log)。

两个代理评价沿用锁定身份。P76-R 在原 80% 门下的结论延续。本轮训练与结果只用于单 Seed 探索。

## 解码和 CPU 流水线断点恢复

对话中断时整个后台进程组结束。复核 compute-1 的 GPU2 已无本实验 CUDA 进程、训练 checkpoint 均已封存。恢复时复用一致的 4,400 条原始解码记录，继续余下请求，并核对所有批次的请求 ID 和权重 SHA。已落盘的 CPU 重构和 ALIGNN 预测按身份读取，未落盘的重构保存在独立尝试目录。中断前最后一张 CPU 进度收据单独保存；GPU 未闭合租约以首次核实进程退出的时间保守计费。恢复前核验 [冻结 SHA](../logs/resume_hash_verification.log)。
