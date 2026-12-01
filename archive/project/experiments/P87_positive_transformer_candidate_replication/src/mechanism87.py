"""Complete targeted CPU diagnostics and run an authorized SAT intervention if admitted."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np
from common87 import *
from eval87 import command,evaluate,held
from report87 import md,table,fb,fmt,test_subset,sd_ci,contrast,REPS,PROXIES,SET_METRICS

def one_seed(s):
    f=directory(s)/"manifests/mechanism.json"
    if f.exists():
        return read(f)
    if not (directory(s)/"test/analysis/cpu_receipt.json").exists():
        return None
    rc=command(["src/mechanism_worker87.py",str(s)],directory(s)/"logs/mechanism.log").wait()
    if rc:
        return None
    return read(f)

def calib():
    import core82
    from data45 import ROLES
    depth=np.load(directory(RUNS[0])/"manifests/adam_depths.npy",allow_pickle=False)
    audit=read(ROOT/"manifests/calibration_receipt.json")
    samples=core82.rows(20000)
    assert len(samples)==len(depth)
    eligible=np.zeros((len(ROLES),2),dtype=np.int64)
    labels=eligible.copy()
    counts=dict()
    for row,m in zip(samples,depth,strict=True):
        r=np.asarray(row["roles"],dtype=int)
        for col,offset in enumerate((2,3)):
            possible=r[:-(offset-1)]
            eligible[:,col]+=np.bincount(possible,minlength=len(ROLES))
            labels[:,col]+=np.bincount(possible[m[:len(possible)]>=offset],minlength=len(ROLES))
    counts=dict(threshold=audit["historical"]["threshold"],valid_counts={n:dict(eligible=eligible[i].tolist(),used=labels[i].tolist())
                   for i,n in enumerate(ROLES)},offsets=[2,3],sha=audit["historical"]["depth_sha256"])
    dump(ROOT/"manifests/adam_role_coverage.json",counts)
    return counts

def gate_prepare(s,d):
    arm=d["arms"]["SATFormer"]
    path=directory(s)
    owner=read(path/"manifests/test_owners.json")["SATFormer"]
    case=read(path/"test/configs/cases.json")[owner]
    assert arm["checkpoint"]==case["sha256"] and case["step"]>0
    ro=read(path/"manifests/test_requests.json")[:100]
    calib=path/"manifests/gate_intervention_calibration.json"
    dump(calib,dict(checkpoint=case["sha256"],source="held-out teacher-prefix calibration, no generation endpoints",
                    means={k:v["mean_per_head"] for k,v in arm["gate"].items()}))
    requests=path/"manifests/diag_requests.json"
    configs=path/"diag/configs/cases.json"
    lock=configs.with_name("execution_lock.json")
    dump(requests,ro)
    dump(configs,{"off":dict(case,disabled=True),"static":dict(case,static_gate=True,static_gate_sha=sha(calib))})
    dump(lock,dict(requests_per_case=100,roster_sha256=sha(requests),cases_sha256=sha(configs),mode="C2"))
    for n in ("reconstruction","runtime","analysis"):
        (path/"diag"/n).mkdir(exist_ok=True)
    (path/"manifests/diag_freeze.sha256").write_text("".join(f"{sha(f)}  {f.relative_to(path)}\n" for f in (requests,configs,lock,calib)))
    return owner

def gate_analysis(owners,seeds):
    measurements={}
    effects={}
    arrays={}
    for s in seeds:
        name=owners[s]
        a=test_subset(s,name,100)
        raw=read(directory(s)/"diag/analysis/metrics.json")
        with np.load(directory(s)/"diag/analysis/boot_tapes.npz",allow_pickle=False) as z:
            data={k:{p:(v["metrics"][p],{m:z[f"{k}/{p}/{m}"] for m in SET_METRICS}) for p in PROXIES}
                  for k,v in raw.items()}
        measurements[s]={k:{p:x[p][0]["joint"] for p in PROXIES} for k,x in (("on",a),*data.items())}
        for k,x in data.items():
            for p in PROXIES:
                d,boot=contrast(dict(n=100,result=a),dict(n=100,result=x),p,"joint")
                effects.setdefault((k,p),[]).append(d)
                arrays.setdefault((k,p),[]).append(boot)
    report={f"{k}/{p}":sd_ci(vals)|dict(request95=np.quantile(np.mean(np.stack(arrays[k,p]),0),[.025,.975]).tolist())
            for (k,p),vals in effects.items()}
    off=report.get("off/ALIGNN",{})
    static=report.get("static/ALIGNN",{})
    p0=[report.get(f"{k}/P0",{}) for k in ("off","static")]
    yes=(tuple(seeds)==RUNS and off["mean"]>=3 and off["request95"][0]>0 and static["mean"]>=0 and
         all(q["request95"][1]>=0 for q in p0))
    return dict(status="PASS" if yes else "INCONCLUSIVE",outcomes=measurements,effects=report)

def main():
    rules=read(ROOT/"manifests/preliminary_decision.json")
    with ThreadPoolExecutor(max_workers=3) as pool:
        records={s:q for s,q in zip(RUNS,pool.map(one_seed,RUNS),strict=True) if q}
    dump(ROOT/"manifests/validation_accuracy.json",{s:q["accuracy"] for s,q in records.items()})
    input_counts=calib()
    sat=rules["SATFormer"]
    decision=dict(status="NOT RUN",reason="未通过预设主复验准入，或剩余 GPU 时间不足")
    if sat.get("mechanism_admitted") and all(s in records and "gate" in records[s]["arms"].get("SATFormer",{}) for s in RUNS):
        reserve=3*(85+2*(5*10+10))
        if held()+reserve+30<=AUTH["max_gpu_seconds"]:
            owners={s:gate_prepare(s,records[s]) for s in RUNS}
            complete=evaluate("diag",RUNS)
            decision=gate_analysis(owners,complete)
    dump(ROOT/"manifests/sat_intervention_decision.json",decision)
    from ada_ablation87 import research
    masks=research(rules)
    dump(ROOT/"manifests/ada_matched_ablation.json",masks)
    summary=[]
    for s,r in records.items():
        for m,q in r["arms"].items():
            scope=q["token_roles"]["roles"]
            all_roles=scope["ALL/all"]
            summary.append([s,m,q["step"],fb(100*r["accuracy"][m]["accuracy"]),fb(all_roles["legal_mass"],4),
                            fb(all_roles["entropy"],4),fb(all_roles["legal_entropy"],4),len(q.get("gate",{})),len(q.get("filter",{}))])
    cover=table(("输入角色","t+2 可用","t+2 实际","t+3 可用","t+3 实际"),
        ([n,v["eligible"][0],v["used"][0],v["eligible"][1],v["used"][1]] for n,v in input_counts["valid_counts"].items()))
    rev=table(("Seed","阶段","更新数","主损失","辅助损失","辅助 Token","梯度总范数均值"),
        ([s,k,q["n"],fb(q["main_mean"],4),fb(q["auxiliary_mean"],4),q["auxiliary_tokens"],fb(q["gradient_norm_mean"],4)]
         for s,r in records.items() for k,q in (r["arms"].get("MTPCurriculumReverse",{}).get("actual_training") or {}).items()))
    ablation=table(("Seed","Mask","匹配控制 ALIGNN%","原 AdaMTP ALIGNN%","Ada−控制 P0","Ada−控制库外"),
        ([s,m,r["variant_ALIGNN"],r["AdaMTP_ALIGNN"],r["Ada_minus_control_P0"],r["Ada_minus_control_novel"]]
         for s,q in masks.get("rows",{}).items() for m,r in q.items()))
    sat_table=table(("Seed","开启 ALIGNN%","关闭 ALIGNN%","静态 ALIGNN%","开启 P0%","关闭 P0%","静态 P0%"),
        ([s,*(v[k][p] for p in PROXIES for k in ("on","off","static"))] for s,v in decision.get("outcomes",{}).items()))
    md("mechanism_and_ablation","# 预测及消融证据\n\n"+table(("Seed","方法","联合更新","留出 Token 准确率%","合法概率质量","全表熵","合法熵","观测 gate 数","观测 EMA 数"),summary)
       +"\n\n## AdaMTP\n\n"+cover+f"\n\n冻结熵差阈值 {input_counts['threshold']:.8f}。矩阵只由 D20000 及固定零步预测得到。表按原生有效标签和模型 offset 掩码计数。"
       +"实际损失、梯度、各角色熵及学习进展在各 Seed 的回执。与 P86 的 69 秒冷成本分开归档。未获得确认性信号时，随机 Mask 和固定覆盖率不会优先增加 GPU 支出。"
       +f"\n\n匹配 Mask 状态 {masks['status']}。"+masks.get("reason","")+"\n\n"+ablation+
       "\n\n随机和固定覆盖控制按每批每个 offset 精确匹配监督数与归一化，固定使用 P87 开发/正式清单。若本轮不足，P88 采用同六条训练及 500 正式请求，先重验标签数和挂账余量。"
       +"\n\n## SATFormer\n\n状态 "+decision["status"]+"。"+decision.get("reason","")+"\n\n"+sat_table+
       "\n\n静态值匹配独立留出前缀上每层每头的门均值。训练后干预与独立静态门训练分开。"
       +"\n\n## MegaEMA\n\n各层实际核半衰期、宽度、残差输出幅度和实际序列长度分桶保存在逐 Seed JSON。若选步回退原始模型，门和 EMA 记无；局部教师误差不替代 C2 主收益。"
       +"\n\n## 逆向课程\n\n"+rev+
       "\n\n在原 P86 调度下逐阶段记录实际标签和损失。尚无同总辅助量的独立静态课表时，只能讨论课程整体。"
       +"\n\n[掩码统计](../manifests/adam_role_coverage.json) · [SAT 实际回执](../manifests/sat_intervention_decision.json) · [CPU 留出准确率](../manifests/validation_accuracy.json)。")

if __name__=="__main__":
    main()
