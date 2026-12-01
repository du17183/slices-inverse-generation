# CPU 审计复算命令

在本目录执行。源数据 SHA 列在 `frozen_inputs.sha256`，相对项目根目录。上游模型归档固定为 `evaluators/assets.csv` 的 URL 和 SHA。现有结果目录使用排他写入保留证据。全量 ALIGNN 复算前应以同目录结构承载独立输出，保留原始定位。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
../../environment/.venv/bin/python src/benchmark.py
../../environment/.venv/bin/python src/graph_split_audit.py
../../environment/.venv/bin/python src/label_supplement.py
../../environment/.venv/bin/python src/test_bsp.py
mkdir -p evaluators/runtime/{dgl,mpl}
DGLDEFAULTDIR="$PWD/evaluators/runtime/dgl" DGLBACKEND=pytorch MPLCONFIGDIR="$PWD/evaluators/runtime/mpl" \
  XDG_CACHE_HOME="$PWD/evaluators/runtime" \
  @WORKSPACE@/matinvent_cpu_environments_20261116b/Env-A/bin/python src/alignn_eval.py
../../environment/.venv/bin/python src/analyze_alignn.py
../../environment/.venv/bin/python src/render_evaluator_reports.py
```

两项官方权重目录内含 optimizer 与 scheduler 的序列化状态。历史首次加载以 weights_only 安全拒绝。现入口通过归档 SHA、限定 opcode 边界并保持 tensor storage 不变，提取 model 子项，以 weights_only 加载，随后 strict 对键与形状。禁止降级到不受限 pickle。

AO 与正式生成脚本不属于当前可执行范围。单 Seed 正式训练进入前须先补齐科学合同，恢复可访问的 CUDA 执行上下文，冻结实际启动权重、唯一验证选择规则及剩余预算。
