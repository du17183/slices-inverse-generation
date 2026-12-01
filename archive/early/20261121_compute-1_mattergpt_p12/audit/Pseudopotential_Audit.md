# 赝势合同

**已直接核查。** 统一使用 SSSP Precision 1.3.0 PBE，允许该发行版选取的 PAW、US 和 NC 类型并存。归档官方 MD5 为 `fde94756886f32ada7bf597547557eb5`，实收归档 SHA256 为 `d91db6b4b3788501d535a5b84ebabf3859ea3e3ac6ea154c4be3718da50f0c85`。原站归档流中断，镜像字节通过官方 MD5，全六个文件再次与官方 JSON 的逐赝势 MD5 核对。输入显式设置 PBE。单位 Ry，两个 cutoff 分别取组成中最高推荐量。

| 元素 | 上游 | 类型 | 价电子 | 半芯态 | 相对论 | WFC/RHO Ry |
|---|---|---|---:|---|---|---|
| Si | PSLibrary | US | 4 | 未含闭壳层半芯 | scalar | 30/240 |
| Na | PSLibrary | PAW | 9 | 2s/2p | scalar | 100/800 |
| Cl | PSLibrary | US | 7 | 未含闭壳层半芯 | scalar | 100/800 |
| Ba | PseudoDojo | ONCV NC | 10 | 5s/5p | scalar | 35/140 |
| S | GBRV 1.4 | US | 6 | 未含闭壳层半芯 | scalar | 35/280 |
| Ag | SG15 | ONCV NC | 19 | 4s/4p | scalar | 55/220 |

UPF header 记录了泛函、价电子和类型，S 的 UPF v1 标签以文本字段记录。Ba、Ag 的 UPF 明示 scalar 且无 SO projector。当前赝势不能原样用于全相对论 SOC。若后续把小隙或重元素顺序用于科学判断，需另锁支持 SOC 的全相对论赝势、重跑自旋和截止收敛。新增成本取决于双分量自旋补偿和收敛，本轮未测。

证据：[pseudos.json](pseudos.json) · [UPF 原文](../runtime/pseudos/) · [SSSP 官方归档](https://archive.materialscloud.org/records/rcyfm-68h65) · [实际镜像下载记录](sssp_mirror_fetch.log)。
