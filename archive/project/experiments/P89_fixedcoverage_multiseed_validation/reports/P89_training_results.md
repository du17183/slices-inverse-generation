# P89 15 次训练

| Seed | 方法 | 总参数 | 新增参数 | 物理更新 | 预热 | 主词元 | 辅助词元含预热 | CUDA更新秒 | 训练持卡 GPU·h | 生成 ms/请求 | 训练峰 GiB | 推理峰 GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8901 | MLE | 51370496 | 0 | 2000 | 0 | 9204490 | 0 | 109.99 | 0.06438 | 104.21 | 5.39 | 0.74 |
| 8901 | K2 | 54522880 | 3152384 | 2000 | 0 | 9204490 | 9140490 | 117.17 | 0.05005 | 104.54 | 5.63 | 0.74 |
| 8901 | AdaMTP | 52083566 | 713070 | 2000 | 50 | 8975813 | 9765790 | 111.52 | 0.06500 | 103.04 | 5.41 | 0.74 |
| 8901 | TypeMatchedRandom | 52083566 | 713070 | 2000 | 50 | 8975813 | 9765790 | 111.16 | 0.05198 | 105.56 | 5.41 | 0.74 |
| 8901 | FixedCoverage | 52083566 | 713070 | 2000 | 50 | 8975813 | 9765790 | 110.96 | 0.05168 | 103.89 | 5.41 | 0.74 |
| 8902 | MLE | 51370496 | 0 | 2000 | 0 | 9199912 | 0 | 109.57 | 0.04681 | 153.80 | 5.32 | 0.74 |
| 8902 | K2 | 54522880 | 3152384 | 2000 | 0 | 9199912 | 9135912 | 117.48 | 0.04938 | 109.88 | 5.60 | 0.74 |
| 8902 | AdaMTP | 52083566 | 713070 | 2000 | 50 | 8968654 | 9765454 | 111.02 | 0.04839 | 109.30 | 5.35 | 0.74 |
| 8902 | TypeMatchedRandom | 52083566 | 713070 | 2000 | 50 | 8968654 | 9765454 | 110.90 | 0.04696 | 113.71 | 5.35 | 0.74 |
| 8902 | FixedCoverage | 52083566 | 713070 | 2000 | 50 | 8968654 | 9765454 | 110.93 | 0.04706 | 185.77 | 5.35 | 0.74 |
| 8903 | MLE | 51370496 | 0 | 2000 | 0 | 9203533 | 0 | 109.40 | 0.04643 | 106.48 | 5.34 | 0.74 |
| 8903 | K2 | 54522880 | 3152384 | 2000 | 0 | 9203533 | 9139533 | 117.25 | 0.04915 | 107.29 | 5.58 | 0.74 |
| 8903 | AdaMTP | 52083566 | 713070 | 2000 | 50 | 8976035 | 9767346 | 111.12 | 0.04770 | 106.31 | 5.33 | 0.74 |
| 8903 | TypeMatchedRandom | 52083566 | 713070 | 2000 | 50 | 8976035 | 9767346 | 111.70 | 0.04787 | 141.44 | 5.33 | 0.74 |
| 8903 | FixedCoverage | 52083566 | 713070 | 2000 | 50 | 8976035 | 9767346 | 111.01 | 0.04763 | 106.48 | 5.33 | 0.74 |

同批带、同初始化、同优化器。Ada 系列预热 50 更新，按原算法统计。训练卡固定为同型号 H20 的 0、6。各臂的显卡物理编号及共享负载单独记录。
| Seed | 阶段 | 任务 | 卡 | UUID | 退出 | 持卡秒 |
| --- | --- | --- | --- | --- | --- | --- |
| 8901 | train | MLE | 0 | GPU-REDACTED | 1 | 49.246 |
| 8901 | train | AdaMTP | 6 | GPU-REDACTED | 1 | 49.255 |
| 8901 | train | MLE | 0 | GPU-REDACTED | 0 | 182.519 |
| 8901 | train | AdaMTP | 6 | GPU-REDACTED | 0 | 184.757 |
| 8901 | train | K2 | 0 | GPU-REDACTED | 0 | 180.163 |
| 8902 | train | AdaMTP | 6 | GPU-REDACTED | 0 | 174.212 |
| 8903 | train | AdaMTP | 6 | GPU-REDACTED | 0 | 171.716 |
| 8902 | train | MLE | 0 | GPU-REDACTED | 0 | 168.504 |
| 8902 | train | K2 | 0 | GPU-REDACTED | 0 | 177.755 |
| 8903 | train | MLE | 0 | GPU-REDACTED | 0 | 167.140 |
| 8903 | train | K2 | 0 | GPU-REDACTED | 0 | 176.953 |
| 8901 | train | FixedCoverage | 6 | GPU-REDACTED | 0 | 186.042 |
| 8901 | train | TypeMatchedRandom | 0 | GPU-REDACTED | 0 | 187.129 |
| 8902 | train | FixedCoverage | 6 | GPU-REDACTED | 0 | 169.412 |
| 8902 | train | TypeMatchedRandom | 0 | GPU-REDACTED | 0 | 169.059 |
| 8903 | train | FixedCoverage | 6 | GPU-REDACTED | 0 | 171.459 |
| 8903 | train | TypeMatchedRandom | 0 | GPU-REDACTED | 0 | 172.318 |
| 8901 | generate | dev | 6 | GPU-REDACTED | 0 | 320.506 |
| 8901 | generate | dev | 0 | GPU-REDACTED | 0 | 328.988 |
| 8902 | generate | dev | 0 | GPU-REDACTED | 0 | 310.260 |
| 8902 | generate | dev | 6 | GPU-REDACTED | 0 | 449.134 |
| 8903 | generate | dev | 6 | GPU-REDACTED | 0 | 401.955 |
| 8903 | generate | dev | 0 | GPU-REDACTED | 0 | 306.852 |
| 8901 | generate | test | 6 | GPU-REDACTED | 0 | 279.810 |
| 8901 | generate | test | 0 | GPU-REDACTED | 0 | 279.254 |
| 8902 | generate | test | 6 | GPU-REDACTED | 0 | 298.423 |
| 8902 | generate | test | 0 | GPU-REDACTED | 0 | 432.701 |
| 8903 | generate | test | 0 | GPU-REDACTED | 0 | 286.892 |
| 8903 | generate | test | 6 | GPU-REDACTED | 0 | 388.979 |
| 8901 | generate | c0 | 0 | GPU-REDACTED | 0 | 51.859 |
| 8901 | generate | c0 | 6 | GPU-REDACTED | 0 | 42.243 |
| 8902 | generate | c0 | 6 | GPU-REDACTED | 0 | 47.004 |
| 8902 | generate | c0 | 0 | GPU-REDACTED | 0 | 44.042 |
| 8903 | generate | c0 | 0 | GPU-REDACTED | 0 | 56.014 |
| 8903 | generate | c0 | 6 | GPU-REDACTED | 0 | 43.313 |
