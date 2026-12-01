# P14 模型和单位合同

| 后端 | 模型与版本 | 模型参数加速路径 | 文件字节 | SHA256 |
| --- | --- | --- | ---: | --- |
| 1M | MatterSim-v1.0.0-1M | 890,034，FP32，关闭 TF32 | 17,932,943 | `28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be` |
| 5M | MatterSim-v1.0.0-5M | 4,548,930，FP32，关闭 TF32 | 91,176,875 | `e3df9fa708725e3d453140646c7d1838324b347a3d1214cf1440522146f872b5` |
| OAM-S | NequIP-OAM-S:0.1 | TorchScript CPU，模型 FP32，ASE 前端默认 float64 | 2,735,873 | `19ace91e7fc1a2eaf457628db25b32935948b5fe29ea28f516e81bf531660c0b` |

MatterSim 使用官方 M3GNet 固定发布提交 `e59b088ee621cafe0df1b399a27299f3e9092ede` 对应权重，元素最大原子序数为 94。加载仅允许 P13 逐位验证的缺失常量缓冲 `sbf.coef`。OAM-S 与 P13 是同一编译文件，89 个类型的精确映射由 P13 模型元数据封存，邻居截止 4.5 Å，模型卡列出 OMat24 预训练和 sAlex／MPTrj 微调。历史 OAM-L 终态计能只用于溯源和抽样代理字段。

三个正式后端共用 ASE 单位接口，长度 Å、总能量 eV、力 eV/Å、应力 GPa。在读取 ASE 应力后统一转为 3×3 张量和 GPa。E/F/S 保存完整原始数组。各势的绝对能量零点分别保留，跨势不做能量减法。优化设定见固定协议。模型的计算来源不同，训练样本有出现重叠的可能，和 PBE 对照有不同证据等级。

[本地权重锁](model_lock.json) · [加载例外记录](loader_compatibility.json) · [MatterSim 固定版本模型卡](https://github.com/microsoft/mattersim/blob/e59b088ee621cafe0df1b399a27299f3e9092ede/MODEL_CARD.md) · [OAM-S 模型卡](https://www.nequip.net/models/mir-group/NequIP-OAM-S%3A0.1) · [OAM 权重发布记录](https://zenodo.org/records/18775904) · [编译类型映射](../../20261121_compute-1_mattersim_p13/audit/nequip_compiled_metadata.json)
