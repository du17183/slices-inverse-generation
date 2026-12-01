"""Quantify mechanism ablations directly on the shared request roster."""
import sys

import numpy as np

import stats46
from stats45 import Equivalences
from study50 import DATA, HERE, PLAN, RUNS, data, dump, key


def paired(stage, pairs):
    result=data(DATA/f"{stage}_generation_results.json")
    n=result["n_per_arm_decode"]
    available=set(result["arms"])
    groups=sorted({row["crystal_group"] for row in data(DATA/"requests.json")[:n]})
    weights=np.random.default_rng(key("generation_group_bootstrap")).multinomial(
        len(groups),np.full(len(groups),1./len(groups)),size=PLAN["bootstrap"])
    summary={}
    for a,b in pairs:
        if a not in available or b not in available:
            continue
        for dec in ("C0","C2"):
            out=[]
            for arm in (a,b):
                path=RUNS/"pilot"/arm/dec
                base=Equivalences(data(path/"matching.json"),data(path/"outcomes.json"),groups)
                measured=np.asarray(base.unique(base.all))/n
                boot=base.bootstrap(weights)/n
                out.append((measured,boot))
            name=f"{a}-{b}:{dec}"
            summary[name]={key_:stats46.effect((out[0][0][i],out[0][1][:,i]),
                (out[1][0][i],out[1][1][:,i]),key_)[0] for i,key_ in enumerate(("unique","novel"))}
    dump(DATA/f"{stage}_mechanism_ablations.json",summary)
    report=HERE/stage/"reports"/f"P50_{stage}_mechanism_ablations.md"
    lines=["# 同方法机制对照","",
           "固定 Train Seed 42，按已锁的生成请求 Crystal Group 配对 bootstrap 10,000 次。"
           "仅检验该同架构机制差异。区间是未跨训练 Seed 的描述。","",
           "|对照|合理唯一率差 pp|95% CI|训练外合理唯一率差 pp|95% CI|","|---|---:|---|---:|---|"]
    for name,row in summary.items():
        u,v=row["unique"],row["novel"]
        lines.append(f'|{name}|{100*u["delta"]:+.2f}|[{100*u["ci"][0]:+.2f}, {100*u["ci"][1]:+.2f}]|'
          f'{100*v["delta"]:+.2f}|[{100*v["ci"][0]:+.2f}, {100*v["ci"][1]:+.2f}]|')
    report.write_text("\n".join(lines)+"\n")
    print(summary)


if __name__=="__main__":
    stage=sys.argv[1]
    candidates={"MuToR":(("R5","R4"),("R5_clock","R4_clock")),
                "LightMTP":(("L4","L5"),("L4_clock","L5_clock"))}
    paired(stage,candidates[stage])
