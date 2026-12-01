# 输入冻结与执行回执

【已直接核查】读取范围先记录 150 个源文件 SHA256，116 个 P46 内部输入同时匹配 P46 封存清单。校验结束后逐一重算。模型、数据顺序、词表、原始 Token、重构终点和历史判定未覆盖。只从 A_train/A_val 读取真实 SLICES，以首 EOS 合同保留历史 C0/C2 完整请求身份。所有新增缓存和证据置于 P55。首个准备脚本缺 import json，修复后完成。NumPy 写出将形状首维序列化成 NumPy 标量调用，初次读取失败。只更正 P55 文件头，所有 29 项 logits 数据段 SHA 逐一确认一致，原始文件头和最初日志保留。

compute-2 CPU FP32，16 个线程上限/进程，明确清空 CUDA_VISIBLE_DEVICES，eval/inference_mode 且参数 requires_grad=False。不调采样函数或重构。资源预检 nvidia-smi 仅查询。实际利用 GPU 0 GPU·h，无设备绑定。继承相同已部署 Python 环境，Torch 实际包路径另由只读环境日志给出。Forward receipt 与 GPU 日志可复核。

[输入 SHA256](../data/input_sha256.json) · [初次准备失败](../logs/preparation_attempt_001.log) · [资源预检](../logs/preflight.log) · [GPU 使用账本](../data/gpu_usage.json)
