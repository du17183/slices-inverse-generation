# P1｜PASS

冒烟完成一轮训练、保存、strict checkpoint 重新加载和 8 条自回归输出。正式基线在附带 train/val 划分从头训练 20 轮，未使用兼容作者权重。

| 项 | 实测/配置 |
|---|---|
| 模型 | 双分支各 8 层，hidden 512，8 头，block 415，训练词表 183 |
| 数据 | train 1906，val 477，seed 42，batch 36，lr 3.3e−4 |
| best checkpoint | 第 18 轮，train CE 0.2982，val CE 0.39081 |
| 最后一轮 | train CE 0.2743，val CE 0.4016 |
| 训练墙钟（分:秒） | 1:47.65（GNU time，含 Python 进程与初始化） |
| 排除开跑前进程的采样显存峰值（PID: MiB） | {3837300: 7172, 3846629: 858, 3848015: 7490, 3867297: 2840} |

最佳权重、配置、词表与校验见 `results/baseline/formal_train/model.sha256`。训练曲线、逐轮 CSV 对应原生 `train.log`，终端日志 `phase.log`。CE 为源码口径，包含 padding；与论文测试集或全量 Alex-20 无可比性。
