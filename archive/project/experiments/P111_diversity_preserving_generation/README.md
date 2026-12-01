# P111 多样性保持约束生成

**GO**。用 160 个独立固定组成目标、480 个目标×推理随机流块，在同一 C2 候选池比较质量排序、MMR 和 MaxMin。正式主试验 4000 个真实生成请求。全项目持卡 **0.178888 GPU·h**，包括已产生的独立支线成本。

每目标输入中冻结原子组成，C2 的其他生成规则不变。三个随机流共用一个冻结 checkpoint，不提供跨训练种子证据。形成能和带隙采用 ALIGNN 代理，带隙是离线参考。

独立 C0 支线 64 个晶体、三采样流。形成能代理命中 B−A 为 -2.60 pp（95% CI [-7.29, +1.56]），无法确认或排除 5pp 下降风险。

## 报告与证据

- [历史审计](reports/P111_Historical_Audit.md)
- [指标协议](reports/P111_Metric_Protocol.md)
- [实验协议](reports/P111_Experiment_Protocol.md)
- [Pilot 与校准](reports/P111_Pilot_Results.md)
- [候选选择与配对结果](reports/P111_Candidate_Selection_Results.md)
- [几何多样性](reports/P111_Diversity_Analysis.md)
- [属性与质量](reports/P111_Quality_Analysis.md)
- [成本与 Pareto](reports/P111_Pareto_Analysis.md)
- [裁决](reports/P111_GO_STOP_Decision.md)
- [正式原始台账](data/test/generated.json) · [候选指纹](data/test/fingerprints.npz) · [重构记录与 CIF 索引](data/test/evaluation/work/endpoint_records.json)
- [完整候选排序](data/test/selection_ledger.csv) · [配对统计](data/test/paired_effects.csv) · [生成与卡时凭据](manifests/)
- [独立 C0 协议](manifests/C0_protocol.md) · [C0 支线结果](reports/P111_C0_Confirmation.md)
- [身份与资源验收](manifests/delivery_verification.json) · [全文件校验清单](SHA256SUMS)

在本目录运行如下即可只读核对文件。统计脚本读取已生成原始账本。

```bash
sha256sum -c SHA256SUMS
export P111_RUNTIME="$PWD/src/runtime.sh"
source "$P111_RUNTIME"
OPENBLAS_NUM_THREADS=1 "$PY111" -B src/stats111.py
```

校验清单含原始结构、属性与失败日志，排除可重建的进程缓存和校验清单自身。统计脚本复算会重新写入新实验目录的分析产物。
