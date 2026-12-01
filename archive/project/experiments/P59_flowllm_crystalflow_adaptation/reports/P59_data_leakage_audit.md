# 固定划分与数据隔离

【已直接核查】复用 P26 Dataset A 的冻结 train/validation/test 及训练工程白名单。全量源 ID、原始 SLICES 字符串、CIF exact SHA 均无跨切分重复。P59 未训练、未从 test 解析几何、未根据 test 选算法、映射、流步数或指标。Atom map 在取得任何模型输出前根据整数图规约冻结。本次不使用旧 Alex 数据。

【无法核查】仅凭字节和精确字符串不能排除不同材料 ID 下的近重复三维结构或同图异表示跨 split。P59 留出测试几何。若未来提出新合同，需独立审计跨 split 周期图与结构近重复，预先规定相似性如何用于审核，不应事后基于测试表现改切分。

[源数据散列、分组与访问范围](../data_audit/cohort.json) · [纳入规则](../configs/cpu_gate.md)
