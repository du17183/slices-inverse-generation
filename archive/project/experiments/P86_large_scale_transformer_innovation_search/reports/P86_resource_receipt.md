# 实际持卡与评价计算

| 设备 | 用途 | 持卡秒 | 退出码 | 启动利用率% |
| --- | --- | --- | --- | --- |
| 6 | train86.py benchmark K2 | 31.320 | 0 | 94 |
| 0 | train86.py benchmark MLE | 31.567 | 0 | 61 |
| 0 | train86.py train MLE | 222.909 | 0 | 0 |
| 6 | train86.py train K2 | 224.516 | 0 | 60 |
| 0 | train86.py benchmark MTPCurriculumForward | 31.818 | 0 | 50 |
| 6 | train86.py benchmark AdaMTP | 31.422 | 0 | 69 |
| 6 | entropy86.py | 68.967 | 0 | 37 |
| 0 | train86.py train MTPCurriculumForward | 226.776 | 0 | 33 |
| 6 | train86.py train AdaMTP | 231.023 | 0 | 21 |
| 0 | train86.py benchmark FSP | 19.000 | 0 | 50 |
| 0 | train86.py train FSP | 221.825 | 0 | 54 |
| 6 | train86.py benchmark MTPCurriculumReverse | 19.402 | 0 | 33 |
| 6 | train86.py train MTPCurriculumReverse | 184.680 | 0 | 43 |
| 0 | train86.py benchmark DepthAttention | 25.008 | 0 | 52 |
| 0 | train86.py train DepthAttention | 256.502 | 0 | 68 |
| 6 | train86.py benchmark SATFormer | 20.756 | 0 | 26 |
| 6 | train86.py train SATFormer | 191.423 | 0 | 26 |
| 6 | train86.py benchmark M3Former | 26.466 | 0 | 71 |
| 0 | train86.py benchmark DCA | 13.200 | 0 | 38 |
| 6 | train86.py train M3Former | 424.336 | 0 | 83 |
| 0 | train86.py benchmark AttnRes | 12.842 | 0 | 66 |
| 0 | train86.py benchmark HiRes | 21.553 | 0 | 35 |
| 0 | train86.py train HiRes | 241.649 | 0 | 74 |
| 0 | train86.py benchmark Differential | 26.294 | 0 | 19 |
| 0 | train86.py train Differential | 290.168 | 0 | 32 |
| 6 | train86.py benchmark mHC | 36.323 | 0 | 17 |
| 6 | train86.py train mHC | 491.738 | 0 | 29 |
| 0 | train86.py benchmark DyT | 22.203 | 0 | 65 |
| 0 | train86.py train DyT | 234.799 | 0 | 0 |
| 0 | train86.py benchmark Engram | 23.865 | 0 | 45 |
| 0 | train86.py train Engram | 240.944 | 0 | 79 |
| 6 | train86.py benchmark VWN | 28.665 | 0 | 88 |
| 6 | train86.py train VWN | 405.994 | 0 | 56 |
| 0 | train86.py benchmark MegaEMA | 23.005 | 0 | 1 |
| 0 | train86.py train MegaEMA | 228.371 | 0 | 13 |
| 6 | train86.py benchmark MBF | 23.461 | 0 | 19 |
| 0 | retry_train86.py benchmark DCA | 32.672 | 0 | 0 |
| 6 | train86.py train MBF | 284.780 | 0 | 29 |
| 0 | retry_train86.py train DCA | 463.507 | 0 | 2 |
| 6 | train86.py benchmark xIELU | 26.066 | 0 | 92 |
| 6 | train86.py train xIELU | 331.455 | 0 | 56 |
| 0 | retry_train86.py benchmark AttnRes | 27.663 | 0 | 77 |
| 0 | retry_train86.py train AttnRes | 487.251 | 0 | 58 |
| 6 | train86.py benchmark HyperConnections | 30.516 | 0 | 29 |
| 6 | train86.py train HyperConnections | 528.472 | 0 | 28 |
| 6 | train86.py benchmark SquaredReLU | 21.063 | 0 | 17 |
| 6 | train86.py train SquaredReLU | 232.974 | 0 | 28 |
| 6 | generate86.py dev | 2050.177 | 0 | 85 |
| 0 | generate86.py dev | 1998.651 | 0 | 48 |
| 6 | generate86.py test | 1867.703 | 0 | 59 |
| 0 | generate86.py test | 1817.776 | 0 | 46 |
| 0 | generate86.py c0 | 197.515 | 0 | 42 |
| 6 | generate86.py c0 | 175.780 | 0 | 16 |
| 6 | generate86.py diag | 28.778 | 0 | 73 |

| 面板 | 请求总数 | CPU 重构墙钟 s | 每结构上限 s | 工作进程数 |
| --- | --- | --- | --- | --- |
| dev | 17800 | 2051.099 | 90 | 54 |
| test | 16400 | 1869.695 | 90 | 54 |
| c0 | 1500 | 186.810 | 90 | 54 |
| diag | 100 | 40.499 | 90 | 54 |

共 15457.591 持卡秒，合计 4.29378 GPU·h。[原始账本](../logs/gpu_budget.json)。
