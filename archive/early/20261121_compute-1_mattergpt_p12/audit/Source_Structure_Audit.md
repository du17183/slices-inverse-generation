# 原始输入认证

**已直接核查。** [P11 原始清单](../../20261121_compute-1_mattergpt_p11/dft_protocol/Technical_Pilot_Manifest.csv) 的四个 CIF 字节 SHA256 均复核，逐例保留原始 CIF 和结构身份。仅将分数坐标包回周期单元并保留原始晶格、原子顺序。对称标签由 spglib 在 0.1 Å、5° 下诊断，QE 程序实际识别的等价操作数和 k 点数另从实际输入与输出取值。

| 四案 | 原始身份 | 原胞原子数 | 实际计量 | 输入空间群 |
|---|---|---:|---|---:|
| Si | P11 mp-149-GGA 已存几何 | 2 | Si₂ | 227 |
| NaCl | P11 mp-22862-GGA 已存几何 | 2 | NaCl | 225 |
| BaS | P11 historical_legacy_1000/SP-0627 Stage 3，Q2 通过 | 2 | BaS | 225 |
| AgS | P11 historical_legacy_1000/SP-0386 Stage 3，Q2 通过 | 4 | Ag₂S₂，约简 AgS | 8 |

后两例由请求 ID 和同 CIF SHA 联接历史代理记录。技术试跑均排除在 P11 A20 主样本之外。空间群文字用于描述，不替代按输入晶体执行的 QE 对称识别。完整来源、晶格参数和匹配标记见 [pilot_input_metadata.csv](pilot_input_metadata.csv)。
