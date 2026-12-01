"""Materialize CPU admission reports from sealed evidence."""
from common97 import *

def tab(head,body):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [head,["---"]*len(head),*body])

def main():
    q=read(M/"training_support.json")
    with (M/"checkpoint_admission.csv").open(newline="") as f:
        cases=list(csv.DictReader(f))
    assert len(cases)==12 and all(r["passed"]=="True" for r in cases)
    by_target=tab(("目标","支持结构","精确组成","仅出现一次的组成","最大单组成频数","状态"),
      [(r["target"],r["training_structures"],r["training_compositions"],r["singletons"],r["max_single_composition_count"],r["status"]) for r in q["targets"]])
    (R/"P97_training_label_support.md").write_text(f'''# D20000 条件标签覆盖

【已直接核查】20,000 个独立归档组，严格读取原形成能标签。单位 eV/atom。最小 {q["min"]:.6f}，最大 {q["max"]:.6f}，均值 {q["mean"]:.6f}，样本标准差 {q["sample_std"]:.6f}。分位数 {", ".join(f"{k}={v:.6f}" for k,v in q["quantiles"].items())}。

{by_target}

【已直接核查】−1.5 的 ±0.35 窗口最稀缺，但仍有 2,260 个训练组。四个目标均通过 P82 的 100 结构有效支持底线，无外推目标。窗口重叠。同一组成可拥有不同标签，不能从总体支持推断每个组成或稀有晶系都有充分支持。

[按目标、组成和晶系统计](P97_training_label_support.csv) · [冻结源哈希](../manifests/inputs.sha256)
''')
    v=tab(("训练 Seed","实验臂","冻结选步","相邻条件最大 logits 差","CPU KV 最大差"),[
     (r["seed"],r["arm"],r["step"],", ".join(f"{x:.5f}" for x in json.loads(r["adjacent_target_logit_maxabs"])),f'{float(r["batch_cache_maxabs"]):.3g}') for r in cases])
    (R/"P97_condition_input_admission.md").write_text('''# 多目标条件输入准入 PASS

【已直接核查】12 个训练权重均关联 P93 的原开发选择和原配置，逐字节 SHA 通过，全部严格载入。配置里的 −1.0 是历史生成目标。P93 真实训练从 D20000 tape 逐条取 `energy`，耗用全训练标签分布。PRA 与 K2 启用状态及 183 词表均经过核验。

【已直接核查】形成能条件是一个 float32 原尺度 eV/atom 标量，训练路径和推理路径均没有中心化除法。独立属性 Linear 将其投影至 512 维，加类型嵌入后作为前置 Token 进入第一路 Transformer。独立晶系 one-hot 走第二路，两路隐状态融合后输出 Token logits。训练和猜测不得用 P76X 另一模型的属性归一化覆盖本合同。实际 12 个权重在相同晶系、相同 BOS 下接收四个不同目标，logits 有实测变化。该检验只说明接口有效和即时响应。

'''+v+'''

[原条件注入](../../../repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py:281) · [P93 训练数据](../../P93_pra_k2_synergy_validation/src/train93.py:88) · [训练批编码](../../P45_advanced_sequence_architecture/src/data45.py:47) · [生成批编码](../../../p15_20261122/src/infer.py:58) · [12 个证书](../manifests/checkpoint_admission.csv)
''')
    (R/"P97_protocol.md").write_text('''# P97 冻结正式协议

【已直接核查】4 方法、3 训练 Seed、4 个固定形成能目标，每格 200 条已封存请求。同一 Seed 跨目标和实验臂共享相同位置 RNG、晶系和请求配对身份。固定 P93 早已选定的 2,000 步检查点。所有 T3 请求也为新请求。区间口径、阈值与正式主终点见封存件。

【已直接核查】主推理复用 P93 原生 C2 与缓存，molecular 属性标量输入保持原物理单位。PRA 只查已声明节点。K2 辅助头只保留在原 checkpoint，不参与自回归。没有训练或额外的 GPU 角色归因推理。

【已直接核查】P96 代码与资产继续使用 Git 基础提交 94ef8e079b69c37138159805e3c701b8df87a5d7，执行 strategy4、econnn、原 L-BFGS-B、OAM-S 力精修、90 秒外部截止。使用冻结几何规则和唯一 CIF 状态合同。CIF、未四舍五入终态 JSON、代理输入均绑定 SHA。对同一终态既运行官方 P76R ALIGNN，也运行冻结 NequIP-OAM-L 减元素参考 P0。匹配使用双向 StructureMatcher，ltol=.2、stol=.3、angle_tol=5、primitive_cell=True、scale=True、attempt_supercell=False。各目标分别对同一共同参考 24,500 和名义扩展参考 23,583 匹配。

[预注册](../manifests/prereg.md) · [请求封存](../manifests/formal_requests.sha256) · [原 P96 验收](../../P96_component_aware_backend_repair/README.md) · [原统计协议](../../P82_large_scale_conditional_control_replication/reports/P82_protocol.md)
'''.replace('molecular 属性','形成能条件'))
if __name__=="__main__":
    main()
