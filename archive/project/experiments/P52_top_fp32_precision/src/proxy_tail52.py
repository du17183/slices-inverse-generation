"""Describe an extreme archived proxy result without changing the primary analysis."""
from collections import Counter
from statistics import mean, median

from common52 import DATA, DESIGN, REPORT, ROOT, RUNS, digest, dump, load

def split(seed,arm,decode):
    p=RUNS/"generation"/str(seed)/arm/decode
    return p,load(p/"outcomes.json")

def qualifies(r):
    return r["eligible"] and r.get("eform_proxy") is not None

def err(r):
    return abs(r["eform_proxy"]+1)

def main():
    cells={(s,a,d):split(s,a,d) for s in DESIGN["seeds"] for a in DESIGN["arms"] for d in ("C0","C2")}
    eligible=[(err(r),k,r) for k,(loc,rr) in cells.items() for r in rr if qualifies(r)]
    tails=sorted(eligible,key=lambda x:x[0],reverse=True)[:5]
    (value,key,worst),second,*_ = tails
    assert key==(42,"T1","C2") and value>10000
    location=cells[key][0]/"reconstruction"
    endpoint=location/worst["structure_json"]
    s=load(endpoint)
    species=Counter(x["species"][0]["element"] for x in s["sites"])
    reference=ROOT/"repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json"
    ref=load(reference)
    shift=sum(n*ref[e] for e,n in species.items())/sum(species.values())
    end_energy=worst["energy_per_atom_eV"]
    assert abs(end_energy-shift-worst["eform_proxy"])<1e-10
    assert abs(s["lattice"]["volume"]/sum(species.values())-worst["volume_per_atom_A3"])<1e-10
    measures={}
    for arm in ("T1","T0","MLE","K2","W3"):
        data={}
        for seed in DESIGN["seeds"]:
            _,rr=cells[seed,arm,"C2"]
            errors=[err(r) for r in rr if qualifies(r) and not (seed==42 and r["request_id"]==worst["request_id"])]
            data[str(seed)]=dict(n=len(errors),mae=mean(errors),median_abs_err=median(errors))
        measures[arm]=dict(seed_values=data,equal_seed_mean=mean(v["mae"] for v in data.values()))
    diffs={arm:measures["T1"]["equal_seed_mean"]-measures[arm]["equal_seed_mean"] for arm in ("T0","MLE","K2","W3")}
    dump(DATA/"proxy_tail_audit.json",dict(outlier=worst,composition_counts=dict(species),reference_shift_eV_per_atom=shift,
        endpoint=str(endpoint.relative_to(RUNS.parent)),endpoint_sha=digest(endpoint),chemical_reference_sha=digest(reference),
        next_largest_error=second[0],eligible_proxy_count=len(eligible),
        tail=[dict(abs_error=e,cell=k,sample=r["sample_id"]) for e,k,r in tails],
        sensitivity=measures,sensitivity_deltas=diffs,scope="post hoc, omit the same request from both arms only for Seed 42 C2; no new model call"))
    base=REPORT/"P52_property_control_analysis.md"
    heading="## 极端代理值的事后核查"
    text=f"""
{heading}

在 {len(eligible):,} 个有限且合理的代理结果中，Seed 42 的 T1/C2 请求 {worst['request_id']} 是最大绝对误差样本。组成 Be4N3，端点势能 {end_energy:,.3f} eV/atom。用同一冻结元素参考均值 {shift:.6f} 算得形成能代理 {worst['eform_proxy']:,.3f} eV/atom。次大绝对误差 {second[0]:.3f} eV/atom。该端点的原子体积 {worst['volume_per_atom_A3']:.6f} Å³/atom，刚过冻结的 2 Å³/atom 下限，结构与代理结果均为有限值。几何门通过只表明符合冻结筛选。现有证据不能确认这个极端代理值的物理真实性或产生原因。

预注册 MAE 保留该样本。作为事后敏感性，仅在 Seed 42 C2 同时从两个比较臂移除这个 Request ID。T1 等权三 Seed 的 MAE 由 10.0433 降至 {measures['T1']['equal_seed_mean']:.4f} eV/atom，T1−T0 变为 {diffs['T0']:+.4f}，T1−MLE 为 {diffs['MLE']:+.4f} eV/atom。其他 Seed 请求及原结构判定不变。该探索性差值不替代预注册门且不用于放行。合理唯一率和排序主门足以独立给出 STOP。

[极端样本和敏感性审计](../data/proxy_tail_audit.json) · [Be4N3 CIF](../runs/generation/42/T1/C2/reconstruction/structures/0476.cif) · [冻结几何及代理定义](../../../scripts/evaluate.py)
"""
    base.write_text(base.read_text().split(heading)[0].rstrip()+"\n"+text)
    decision=REPORT/"P52_decision.md"
    s=decision.read_text().split("\n## 代理尾部核查")[0].rstrip()
    decision.write_text(s+f"""

## 代理尾部核查

C2 的代理均值由一个极端 Be4N3 预测显著拉高。其冻结代理为 {worst['eform_proxy']:,.3f} eV/atom。保留预注册结果后另做事后敏感性，同步移除 Seed 42 两臂的同一请求时，FP32−FP16 的 C2 MAE 差为 {diffs['T0']:+.4f} eV/atom。没有稳定的代理误差改善证据。STOP 同时由排序与结构产出门支持。[属性报告](P52_property_control_analysis.md)
""")
    print(key,worst["request_id"],value,diffs,flush=True)

if __name__=="__main__":
    main()
