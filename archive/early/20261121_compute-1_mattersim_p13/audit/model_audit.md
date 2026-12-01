# 权重与加载审计

微软两套公开 M3GNet checkpoint 来自 Git 提交 `e59b088ee621cafe0df1b399a27299f3e9092ede`。1M 官方原始文件下载到当前目录，5M 使用已验证本地文件并与官方固定提交的内容流 SHA256 比对。模型卡提供 MIT 许可，报告 M3GNet 约 880K 与 4.5M 参数，实际计数如下。两套 MatterSim 给定最大原子序数 94，本轮 Si、Na、Cl、Ba、S、Ag 通过模型索引与实际前向。训练组合覆盖无法由元素索引或四案反推。

| 后端 | 版本 | 计算设备 | 参数量 | 文件字节 | SHA256 |
| --- | --- | --- | --- | --- | --- |
| 1m | MatterSim-v1.0.0 | cuda:0 | 890034 | 17932943 | `28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be` |
| 5m | MatterSim-v1.0.0 | cuda:0 | 4548930 | 91176875 | `e3df9fa708725e3d453140646c7d1838324b347a3d1214cf1440522146f872b5` |
| nequip_s | NequIP-OAM-S:0.1 | cpu | TorchScript | 2735873 | `19ace91e7fc1a2eaf457628db25b32935948b5fe29ea28f516e81bf531660c0b` |
| nequip_l | NequIP-OAM-L:0.1 | cpu | TorchScript | 39328715 | `d5471e528161b67b74391917e190aefcac87b4dc8650eb7b2af4ec56aa6bd04e` |

首轮对原生非严格加载又额外施加全键严格校验，1M 在预测前被拦截。CPU 核查确认两套已认证官方权重唯一缺项为 `sbf.coef`，它在旧版由字面张量构造，1.2.3 把同一张表注册为缓冲区。两版构造值逐位相等，两套权重的可训练键齐全，无额外键。修复版只允许这一个已核验缺项并复核 GPU 缓冲区字节。Si 的卸载、重载、同输入 E/F/S 比较和真实单步记录均保留。优化框架的 ASE 日志参数修复仅影响调用兼容性。

[模型卡固定版本](https://github.com/microsoft/mattersim/blob/e59b088ee621cafe0df1b399a27299f3e9092ede/MODEL_CARD.md) · [MatterSim 论文](https://arxiv.org/abs/2405.04967) · [缓冲区实测](loader_compatibility.json) · [原始失败](attempt_001/gpu_smoke.log)
