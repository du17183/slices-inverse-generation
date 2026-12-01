# P96 多分量感知 SLICES 重构

**工程回归通过。PRA 的结构产出差保留，现有证据仍不足以将 PRA 定为第二个深度学习算法创新。**

- 【已直接核查】P93 的 194 个旧矩阵异常均复现并修复。199 个历史断连图在现有观测下全部返回参数族，没有唯一 CIF。
- 【已直接核查】P95 的 48 条历史输入各执行两次。原有的 24 个 CIF 字节保持，包含原来就未通过合理性规则的 2 个诊断 CIF。24 条旧失败分为 16 个参数族和 8 个显式缺格基数值失败。
- 【已直接核查】P92/P93 的 8,100 条请求均用 P96 规则重新分流。7,553 个原有几何 CIF 与冻结收据逐位对应。58 个旧异常进入 CPU 复核，其中 1 个超时。7,548 个请求取得合格 `UNIQUE_CIF` 终态。
- 【已直接核查】P93 中 PRA-MLE 和 PRA-K2 的几何 CIF 净差仍是 +54 和 +45，合格 `UNIQUE_CIF` 净差为 +54 和 +44。结构去重后合理唯一净差为 +52 和 +48。
- 【已直接核查】测试和历史复评均只使用 CPU。连通几何复用原 OAM-S 计算路径及冻结阈值。已确认同一字节的端点复用原代理预测，本轮无新 ALIGNN/P0 推理、DFT、Transformer 生成或训练。GPU·h 为 0。

## 交付索引

| 内容 | 路径 |
| --- | --- |
| 最终裁决、六张结果表与 20 个问题 | [最终裁决](reports/P96_final_decision.md) |
| 数学推导、旧异常交叉映射和逐原边证书 | [矩阵修复](reports/P96_matrix_dimension_repair.md) · [194 行交叉映射](manifests/P96_matrix_failure_crosswalk.csv) · [有向边见证](reports/P96_original_directed_edge_witnesses.csv) |
| 共晶胞与跨分量参数族 | [数学合同与合成验证](reports/P96_component_aware_reconstruction.md) · [199 个专项](reports/P96_disconnected_199_reconstruction.md) |
| GFN-FF 径向和角向守卫 | [守卫与回归](reports/P96_gfnff_numerical_guard.md) |
| 历史成功与失败重复回放 | [48 条原输入](reports/P96_48_case_regression.md) · [补充正常对照及 P73/P75](reports/P96_backend_regression.md) |
| P92/P93 冻结结构、代理与统计 | [19 组复评报告](reports/P96_historical_model_re_evaluation.md) · [8100 行逐样本结果](data/P96_historical_8100_results.csv) · [配对效应](reports/P96_p93_paired_effects.csv) |
| CPU 成本、运行回收和版本 | [成本报告](reports/P96_compute_and_reliability.md) · [CPU 账本](manifests/P96_cpu_resource_ledger.json) · [源码和运行时 SHA](manifests/P96_source_and_runtime_sha256.csv) |
| 实验身份与验收 | [封存合同](manifests/engineering_protocol.md) · [历史输入 SHA](manifests/P96_primary_inputs_sha256.csv) · [验收](manifests/P96_final_verification.json) · [SHA256SUMS](SHA256SUMS) |

## CPU 入口与复查

`src/reconstruction_backend.py` 提供图认证与重构入口。默认图模式可求解矩阵、输出参数族或基于独立观测验证结构。连通几何计算使用 `src/guarded_cpu96.py` 中的 `GeometryDeadline` 在独立进程启动，继承 90 秒单结构墙钟限制。CPU 后端编译资产是现有本地资产。

加载 `src/env.sh` 后可运行以下命令检查交付。完整重放请复制独立的源码与合同到同级新目录，依次执行证据封存、矩阵回归、几何和 GFN-FF 回归，再执行历史复评。原始目录与本交付的成功收据均保持只读。

```bash
source src/env.sh
"$PY96" -m unittest discover -s tests -v
sha256sum -c --quiet SHA256SUMS
```

原 SLICES 源码对应提交 `94ef8e079b69c37138159805e3c701b8df87a5d7`。本项目独立的 `reconstruction-p96-component-aware` Git 引用固定该提交，P96 新实现作为本目录中的源码覆盖层保存。分支快照和模型缓存位于 `runtime/`，原源码仓库与训练资产没有写入。已产生的数据、失败日志与输出验收哈希随交付保存。
