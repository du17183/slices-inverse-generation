"""Apply the frozen six-dimension ranking to reproducible generation runs."""
from study50 import DATA, HERE, PLAN, data, dump

DECODE=("C0","C2")
STRONG=("M2","M5")
WEIGHTS=(25,20,15,15,15,10)


def grade(a, result, verdict):
    cells={(x["arm"],x["decode"]):x for x in result["cells"]}
    e=result["effects"]
    diff=lambda b,d,k:e[f"{a}-{b}:{d}"][k]["delta"]
    points=[diff("M2",d,"unique") for d in DECODE]
    if max(points)<=0:
        generation=1
    elif min(points)<PLAN["noninf"]:
        generation=2
    elif max(points)<PLAN["gain_min"]:
        generation=3
    else:
        generation=5 if any(points[i]>=PLAN["gain_min"] and e[f"{a}-M2:{d}"]["unique"]["ci"][0]>0
                           for i,d in enumerate(DECODE)) else 4
    paired_modes=2*sum(all(diff(b,d,"unique")>=PLAN["noninf"] for b in STRONG) for d in DECODE)
    paired_modes+=any(all(diff(b,d,"unique")>0 for b in STRONG) for d in DECODE)
    novelty_geometry=0
    for d in DECODE:
        novelty_geometry+=all(diff(b,d,"novel")>=PLAN["noninf"] for b in STRONG)
        novelty_geometry+=all(diff(b,d,"geometry_ratio")>=PLAN["diversity_ratio"] for b in STRONG)
    if novelty_geometry==4 and all(
            min(diff(b,d,"novel") for b in STRONG)>0 or min(diff(b,d,"geometry_ratio") for b in STRONG)>1
            for d in DECODE):
        novelty_geometry+=1
    std=data(DATA/"identity_lock.json")["reused"]["M2"]["training_active_s"]
    cost_ratio=verdict["active_training_s"]/std
    cost=5-sum(cost_ratio>cut for cut in (.9,1.,1.2,1.5))
    if any(cells[a,d]["reasonable_unique_min"]<.8*cells[b,d]["reasonable_unique_min"]
           for b in STRONG for d in DECODE):
        cost-=1
    score=[generation,paired_modes,novelty_geometry,max(0,cost),1,4 if a.startswith("L") else 5]
    return dict(arm=a,score=score,total=sum(s*w/5 for s,w in zip(score,WEIGHTS,strict=True)),
                full_or_clock="clock" if a.endswith("_clock") else "exposure",
                verdict=verdict["verdict"], K2_effects_pp=[round(x*100,3) for x in points],
                time_ratio=cost_ratio,reason="原作者机制及可审计的等时和等曝光移植")


def main():
    results=[]
    for stage in ("TOP","MuToR","LightMTP"):
        result=DATA/f"{stage}_generation_results.json"
        if not result.exists():
            continue
        decisions=data(DATA/f"{stage}_decision.json")
        for a,r in decisions.items():
            results.append(dict(method=stage,**grade(a,data(result),r)))
    results.sort(key=lambda r:(-r["total"],r["arm"]))
    dump(DATA/"ranking.json",results)
    lines=["# P50 候选排序","",
       "分值按冻结的六类权重线性组合。等时间点和等曝光点分别展示，统计放行独立于相对排序。",
       "TOP 用 T4 表示原方法。MuToR 用 R5 表示作者默认随机范围，R4 是本项目固定偏移消融。","",
       "|模式|候选及运行臂|生成/综合/新颖多样/计算/专用/复现 (各 0–5)|加权分 /100|判定|",
       "|---|---|---|---:|---|"]
    for r in results:
        lines.append(f'|{r["full_or_clock"]}|{r["method"]} {r["arm"]}|{r["score"]}|{r["total"]:.1f}|{r["verdict"]}|')
    for stage in ("TOP","MuToR","LightMTP"):
        if not any(r["method"]==stage for r in results):
            lines.append(f"|—|{stage}|未取得同口径数据|—|未评分|")
    lines += ["","[排序规则](../config/ranking_rubric.md) · [逐臂机器读出](../data/ranking.json)"]
    (HERE/"reports/P50_candidate_ranking.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
