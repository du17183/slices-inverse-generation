"""Create the final delivery index after decision and verification."""
from io110 import *

def put():
    q=read(M/"decision.json")
    v=read(M/"verification.json")
    nn=read(D/"non_eos_summary.json")["panel"]["fresh_test"]["primary"]
    s={e["outcome"]:e["test"] for e in q["primary"]}
    def mainline(r):
        l,u=r["ci95"]
        return f"{100*r['mean_a']:.2f}% → {100*r['mean_b']:.2f}%, B−A {100*r['delta']:+.2f} pp，95% CI [{100*l:+.2f}, {100*u:+.2f}] pp"
    (H/"README.md").write_text(f"""# P110 · Paired Free-Completion Impact Audit

**{q['status']}**。同 checkpoint 下完成 96 个 Pilot 晶体与 237 个独立测试晶体。科学运行总计 **{q['gpu_hours']:.5f} GPU·h**，GPU 已释放，训练更新 0。

- C2-Greedy 合理 CIF 率 {mainline(s['valid'])}。
- C2-Greedy 形成能代理命中率 {mainline(s['eform_hit'])}。
- 非 EOS 的 236 个新独立严格配对测得 JS {nn['mean']:.4f} nat，95% CI [{nn['ci95'][0]:.4f},{nn['ci95'][1]:.4f}]。覆盖早、中、晚的比较各有数据。
- 主终点采用全请求口径。带隙及联合指标是原始参考的离线诊断，形成能与带隙预测均为代理。自由完成面板主要位于闭合附近。没有以 Token 差异替代材料指标。

[历史审计](reports/P110_Historical_Audit.md) · [预注册协议](reports/P110_Free_Completion_Protocol.md) · [自由完成结果](reports/P110_Generation_Results.md) · [材料质量](reports/P110_Material_Quality_Analysis.md) · [非 EOS 泛化](reports/P110_NonEOS_Generalization.md) · [裁决](reports/P110_GO_STOP_Decision.md)。

[冻结方案](manifests/plan.json) · [验证收据](manifests/verification.json) · [SHA256](SHA256SUMS)。逐批 FP32 logits 与输入、终态 SHA 见 [Pilot](data/pilot/generation_receipt.json) 和 [独立 test](data/test/generation_receipt.json)。结构文件和属性原始记录见 [Pilot](data/pilot/property_records.json) 与 [独立 test](data/test/property_records.json)。脚本、异常、独立预算证据均保存在当前目录。
""")

if __name__=="__main__":put()
