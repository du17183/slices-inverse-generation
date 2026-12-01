"""Freeze formal size, comparison baseline and costs from development only."""
from collections import Counter
import math
from statistics import median

from common61 import H,dump,digest,load
from run61 import ARMS,P


def rows(phase,arm):
    return [r for fn in sorted((H/f"reconstruction/{phase}").glob(f"score_{arm}_*.json")) for r in load(fn) if r["arm"]==arm]


def validate_smoke():
    receipt=load("metrics/smoke_receipt.json")
    assert receipt["n"]==32 and all(receipt["arm_counts"][a]==32 for a in ARMS)
    gate={}
    for k in ARMS[1:]:
        rr=rows("smoke",k)
        assert len(rr)==32
        assert all(r["fixed_token_ok"] in (True,None) for r in rr)
        assert any(r["reasonable"] for r in rr)
        gate[k]=dict(ok=sum(r["reasonable"] for r in rr),fixed=sum(r["fixed_token_ok"] is True for r in rr))
    dump("metrics/gpu_smoke_gate.json",gate)


def ledger_s(phase):
    r=(H/f"metrics/{phase}_lease.tsv").read_text().splitlines()[-1].split("\t")
    assert len(r)==6 and r[-1]=="0"
    return float(r[4])-float(r[3])


def freeze():
    validate_smoke()
    records=load("metrics/dev_progress.json")
    receipt=load("metrics/dev_receipt.json")
    assert receipt["n"]==P["dev"]
    spent=ledger_s("smoke")+ledger_s("dev")
    available=min(2440,3600-spent-30)
    # Includes CPU reconstruction while the single GPU context is resident.
    runtime_per_request=1.5*ledger_s("dev")/P["dev"]
    nominal=min(P["formal_target"],20*int(available/runtime_per_request/20))
    if nominal<P["formal_min"]:
        raise RuntimeError(f"Budget insufficient for >=300: estimated {nominal} requests")
    base={r["structure_class"] for r in rows("dev","base") if r["structure_class"] is not None}
    by={}
    for k in ARMS:
        rr=rows("dev",k)
        added={r["structure_class"] for r in rr if r["novel"] is True}-base
        by[k]=dict(added=len(added),reasonable=sum(r["reasonable"] for r in rr),
                   c2_failures=dict(Counter(r["readout_status"] for r in rr if r["readout_status"]!="OK")))
    # Candidate-independent selector, tied toward a simpler constraint.
    baseline=max(("A2","A3","A4"),key=lambda a:(by[a]["added"],by[a]["reasonable"],-int(a[1])))
    stages=records["costs"]
    def normalized(a,fn):
        return median(fn(b)/n for b,n in zip(stages[a],[20,20,20,4],strict=True))
    # 100% primary device and CPU caps correspond to 60% of the projected
    # full A0 or measured strongest baseline. Cap in matcher service is separate.
    p=.6*nominal
    bounds=[
      p*normalized("A0",lambda b:b["device_span_s"]),
      p*max(normalized(a,lambda b:b["generation_cpu_s"]+b["parse_reconstruct_cpu_s"]) for a in ("A0",baseline)),
      p*max(normalized(a,lambda b:b["match_cpu_s"]) for a in ("A0",baseline)),
    ]
    assert all(b>0 for b in bounds)
    uncovered=sum(r["readout_status"] in {"EOS_UNCOVERED","NO_LOCAL_JOINT_SUPPORT"} for r in rows("dev","A5"))
    a6_gate=100*uncovered/P["dev"]>=P["a6_dev_uncovered_pp_required"]
    dump("metrics/development_summary.json",dict(arms=by,strongest_simple=baseline,n=P["dev"],a5_global_residual=uncovered,
         a6_size_gate=a6_gate,a6_executed=False))
    text=f"""# P61-C 预注册（正式请求提交前）

本轮一套既有 MDLM 训练 Seed 42。历史只诊断；32 冒烟与 64 开发均独立，正式前冻结 roster。正式每臂 {nominal} 条、每批 20，16 步、P60 B3 随机 Token 规则和 20% 编辑，目标 −1.0 eV/atom。MDLM 和 MatterGPT 两份权重以工程 SHA 锁为准。开发按新增新颖唯一第一、合理数第二、复杂度第三选最强简单约束 **{baseline}**。无训练。

**第一主终点**为 100% 双/三资源同时设限下，相对同一真实初始 C2 池的新增训练集外合理唯一结构。A0、A5 与 {baseline} 使用同一个冻结预算（GPU 时间线 {bounds[0]:.6f}s，重构与宿主 CPU service {bounds[1]:.6f}s，匹配 {bounds[2]:.6f}s）。预算由 64 开发阶段的每请求时间中位数乘正式 n 的 60%估算。使用 25/50/75/100% 四点，100% 决策。每批发出前只读取上一已完成批记账；完成时新费用越线则关闭该预算流，最后一批实际费用和失败全记，端点不计入该预算产出。之后的相同请求数实验独立记账，不补入预算池。共同初始成本单列且同账。正式资源容量投影用全开发持卡时间 ×1.5；支持规模不足300即 STOP。

**机制和护栏**：A5 对 A1 完整 C2 回放失败率至少下降 5 pp，非法 U/V 首故障至少减半。A5 对 A3/A4 的同请求新颖唯一均应提高，且同预算相对 A0、{baseline} 新颖唯一均 ≥+5%，配对95%区间下界 >0。相对 A0，所有实际提交（含越界尝试）合理率差 ≥−2 pp，报告交叠 Request Group 配对池和全流结果。主要几何度量为 P30 等数量平均两两距离，追加编辑内部与合并池皆报告；预算后合并池至少 +5%，关键几何辅助距和簇比例不得小于对照 95%。代理同请求共同覆盖 MAE ≤+0.05 eV/atom，同时保留所有请求作有效命中分母。所有概率、固定 Token、无隐藏目标、失败显式记录为硬门。A6 只在开发 A5 全局尾端失败 ≥5 pp 且完整推断经验证时放行，本轮开发尾端错误 {uncovered}/64，未实现验证的全局解。

**Bootstrap**：根据冻结 Request Group 重抽（4,000 次），按已提交原始顺序保留块、保留每一预算策略实际执行尝试和完成状态，用匹配缓存重复计算集合去重、新颖与预算下配对差。对反事实虚拟账本，重抽样不引入未提交数据；因此区间是固定实际停止轨迹的条件区间。另报告去重重抽中心偏移的校正敏感性，并对已提交的预算块按组抽样权重分摊实际成本，在原顺序下重新执行上限和停止规则。成本分摊不是新的 GPU 测量。几何按结构类和请求组的联合重抽，统计等数量的整体、追加和相对共同池的差。报告总体与共同请求护栏，不从多个结果挑最佳。

GO 必须机制、比较和护栏全过。CONDITIONAL GO 只给真正有相对简单方法的新增收益、仅多样性或不确定性未过且有明确复核问题的情况。无独立收益、计算收益抵消、实际合理性或属性明显退化即 STOP。
"""
    file=H/"reports/P61C_preregistered_analysis.md"
    with file.open("x") as fd:
        fd.write(text)
    dump("configs/formal_lock.json",dict(n=nominal,baseline=baseline,caps=bounds,
          prereg_sha256=digest(file),dev_receipt_sha256=digest(H/"metrics/dev_receipt.json"),
          runtime_estimate_s=nominal*runtime_per_request,gpu_seconds_preformal=spent))
    print(nominal,baseline,bounds,a6_gate,flush=True)


if __name__=="__main__":
    import sys
    validate_smoke() if sys.argv[1]=="smoke" else freeze()
