# 协议及初始化

| 臂 | 原骨干张量 SHA256 | K2 Block 张量 SHA256 | SSM 与记忆张量 SHA256 |
| --- | --- | --- | --- |
| A1 | `cfe2d330ee40cfe3e6c708ad41dfd450a340b84eeb92a5bdf17f9ab96637ee40` | `ad635e8c0acd106c91f9acbac4c25115fd017510da6acc8d7b7d5e3e02dc67bc` | `7b3751702de5060ec3b332296a8ba5f44af62cfe4684fe23c5d7fc59ceb6ae1b` |
| A2 | `cfe2d330ee40cfe3e6c708ad41dfd450a340b84eeb92a5bdf17f9ab96637ee40` | `ad635e8c0acd106c91f9acbac4c25115fd017510da6acc8d7b7d5e3e02dc67bc` | `7b3751702de5060ec3b332296a8ba5f44af62cfe4684fe23c5d7fc59ceb6ae1b` |
| A3 | `cfe2d330ee40cfe3e6c708ad41dfd450a340b84eeb92a5bdf17f9ab96637ee40` | `ad635e8c0acd106c91f9acbac4c25115fd017510da6acc8d7b7d5e3e02dc67bc` | `7b3751702de5060ec3b332296a8ba5f44af62cfe4684fe23c5d7fc59ceb6ae1b` |

P57-A 的固定零标量初始化复用，历史封存权重不着磁盘写入。同一 Seed42 的骨干和额外 K2 Block 完全相同，A2/A3 部件参数及初始值完全相同。A1 不分配节点表、不访问检索。A4 是同一个 A3 检查点。W3 和 A0 的历史 SHA 已锁，两个强对照都用本轮新请求。早期 CPU 准备发现训练最长样本的 EOS 处于标签槽 415，模型输入窗保持 415，随后以原 P46 的 EOS 标签口径修复。CPU 合同中冻权零门逐位一致、梯度及未来扰动已核查。

[初始化/输入清单](../manifests/frozen.json) · [CPU 工程回执](../data/cpu_qa.json)
