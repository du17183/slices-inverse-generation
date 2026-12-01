# 损失与同一装批原则

A0/B0 用原始字符串，两位相同访问。A1/B1、B2、B3 读取同一对原始＋随机等价字符串。同一个 Group Schedule、共同初始化及随机种子只改变损失。A2/A3 分别重复 BFS 和相邻交换结果作为长度和视图曝光控制。K=1 只代表一个事件，若以 dropout 重复计算两次，则对两个同一序列估计量求均值。显式 padding label −100，组内分母为两个路径长度的均值，组间按有效 Token 权重合并。同元组 stable min anchor 避免绝对 NLL 较大导致下溢。

[损失代码](../src/loss62.py) · [装批源码](../src/train62.py) · [共享批次](../manifests/schedule.npy)
