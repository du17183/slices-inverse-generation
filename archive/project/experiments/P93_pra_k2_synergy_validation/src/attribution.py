"""Read the existing P92 synthesis and scoring artifacts before new training."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np

from core86 import read,dump,sha
from resample65 import catalogue

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent
P92=EXP/"P92_structured_transformer_architecture"
S=P92/"runs/9201"
ARMS=("MLE","K2","PRA")


def allrows(n):
    ledger=read(S/"manifests/test_owners.json")["selected"]
    return read(S/"test/analysis"/f"rows_{ledger[n]}.json")


def examine(rows):
    n=len(rows)
    seen=set()
    rep={}
    for i,q in enumerate(rows):
        if not q["reasonable"]:
            continue
        previous=next((j for j in q["assoc"] if j in seen),None)
        if previous is None:
            seen.add(i)
        rep[i]=i if previous is None else previous
    novel={i for i in seen if rows[i]["ref"]["common"] is None and "common" not in rows[i]["ref_unknown"]}
    assert len(rep)==sum(q["reasonable"] for q in rows)
    z=dict(n=n,reasonable=len(rep),unique=len(seen),novel=len(novel),properties={})
    for k in ("ALIGNN","P0"):
        hit={i for i in rep if rows[i][k] is not None and abs(rows[i][k]-rows[i]["target"])<=.35}
        rep_hit=set(rep[i] for i in hit)
        finite=[(q[k],q["target"]) for q in rows if q["reasonable"] and q[k] is not None]
        predictions=np.array([p for p,_ in finite])
        y=np.array([u for _,u in finite])
        w=dict(raw_hits=len(hit),unique_hits=len(rep_hit),novel_hits=len(rep_hit&novel),scored=len(finite),mae=float(np.mean(abs(predictions-y))),
               quantiles=np.quantile(predictions,[.05,.25,.5,.75,.95]).tolist(),
               low=int((predictions<y-.35).sum()), high=int((predictions>y+.35).sum()),n_by_size={},n_by_composition={})
        use=list(dict(q,hit=(i in hit)) for i,q in enumerate(rows))
        for key,fn in (("n_by_size",lambda q: "≤4" if q["natoms"]<=4 else "5–8" if q["natoms"]<=8 else "≥9"),
                       ("n_by_composition",lambda q:q["formula"])):
            keys=defaultdict(list)
            for i in rep:
                keys[fn(rows[i])].append(i)
            for g,arr in sorted(keys.items(),key=lambda d:(-len(d[1]),d[0])):
                ids=set(arr)
                w[key][g]=dict(reasonable=len(ids),scored=sum(rows[i][k] is not None for i in ids),raw_hits=len(ids&hit),
                    novel_reps=len(ids&novel),novel_hits=len(ids&rep_hit&novel))
        values=catalogue(use,np.ones((1,n),dtype=int),np.arange(n),n,"common")
        assert round(values["joint"][0]*n/100)==w["novel_hits"]
        z["properties"][k]=w
    return z


def table(labels,rows):
    return "\n".join("| "+" | ".join(map(str,q))+" |" for q in (labels,["---"]*len(labels),*rows))


def main():
    data={arm:allrows(arm) for arm in ARMS}
    assert all([q["request"] for q in v]==[q["request"] for q in data["MLE"]] for v in data.values())
    result={arm:examine(rows) for arm,rows in data.items()}
    ids=read(S/"manifests/test_owners.json")["selected"]
    keys={m:read(S/"test/configs/cases.json")[ids[m]] for m in ARMS}
    frozen={m:read(S/"manifests"/f"heldout_{m}.json") for m in ARMS}
    raw={}
    props=[]
    for m in ARMS:
        for prop,w in result[m]["properties"].items():
            props.append((m,prop,w["scored"],f'{w["mae"]:.4f}',w["low"],w["raw_hits"],w["high"],w["unique_hits"],w["novel_hits"],
                          f'{100*w["novel_hits"]/result[m]["novel"]:.2f}%'," / ".join(f"{v:.3f}" for v in w["quantiles"])))
    for m in ("PRA","K2"):
        gm=[]
        for a,b in zip(data["MLE"],data[m],strict=True):
            if not a["reasonable"] and b["reasonable"]:
                gm.append(b)
        lost=[a for a,b in zip(data["MLE"],data[m],strict=True) if a["reasonable"] and not b["reasonable"]]
        raw[m]=dict(gained=[q["request"] for q in gm],lost=[q["request"] for q in lost],gained_size=dict(Counter(q["natoms"] for q in gm)),
                    gained_composition=dict(Counter(q["formula"] for q in gm)),
                    gained_hit={k:sum(q[k] is not None and abs(q[k]-q["target"])<=.35 for q in gm) for k in ("ALIGNN","P0")})
    ptr=frozen["PRA"]["mechanism"]["pointer"]
    c0=read(P92/"manifests/c0_c2_descriptive.json")["9201"]
    ref=EXP/"P82_large_scale_conditional_control_replication/reports/P82_multitarget_condition_control.md"
    with ref.open() as p:
        multi=[line.strip() for line in p if line.startswith("|")][:14]
    hist=[["MLE",*[]]]
    txt=["# P92 历史 PRA 自由生成收益归因","",
         "用冻结端点与原始去重规则，保持请求顺序。原始 hit 在合理请求中计，唯一类中任一成员命中即可。共同库外资格以原贪心代表判定。",
         "",table(("方法","合理数 / 请求","唯一数 / 合理","库外唯一数 / 唯一"),
         [(a,f'{x["reasonable"]}/{x["n"]} ({100*x["reasonable"]/x["n"]:.2f}%)',
            f'{x["unique"]}/{x["reasonable"]} ({100*x["unique"]/x["reasonable"]:.2f}%)',
            f'{x["novel"]}/{x["unique"]} ({100*x["novel"]/x["unique"]:.2f}%)') for a,x in result.items()]),"",
         table(("方法","代理","评分数","MAE","偏低","命中","偏高","唯一类命中","库外唯一类命中","库外类条件命中","5/25/50/75/95分位"),props),"",
         "## 同请求何处增减","",
         f"PRA 在 {len(raw['PRA']['gained'])} 个原 MLE 失败请求上生成合理结构，在 {len(raw['PRA']['lost'])} 个原 MLE 合理请求上失败。新增合理结构按节点数和组成分层记录。"
         f"其中 ALIGNN/P0 原始命中分别为 {raw['PRA']['gained_hit']['ALIGNN']} / {raw['PRA']['gained_hit']['P0']}。"
         "同 RNG 请求配对是输出比较，具体生成路径分叉后对应结构只作描述。",
         "",
         table(("方法","代理","节点数","合理","可评分","原始命中","库外唯一类","库外命中"),
             [(a,k,g,b["reasonable"],b["scored"],b["raw_hits"],b["novel_reps"],b["novel_hits"])
             for a,x in result.items() for k,q in x["properties"].items() for g,b in q["n_by_size"].items()]),"",
         "## 收益、条件与约束","",
         "PRA 增加了合理且库外的候选，ALIGNN 的库外条件命中比例同时下降，因此联合产出没有上升。组成级全表、原始分位数与配对 ID 在 JSON。",
         "冻结的 128 个教师前缀上，模型本身的条件交换 NLL 另见 JSON。P92 只有一个生成目标。下方历史四目标是 P82 原模型的描述性背景。",
         "",*multi,"",
         table(("方法","长距>96 Top1%","U合法质量%","C2拒首选/掩码位置","前100 C0联合%","同批C2联合%"),
           [(m,f'{frozen[m]["structure_summaries"]["ref_gt96"]["top1"]*100:.2f}',
             f'{frozen[m]["structure_summaries"]["U"]["legal_mass"]*100:.3f}',
             f'{frozen[m]["live_C2"]["argmax_changed"]}/{frozen[m]["live_C2"]["masked_steps"]}',
             c0[m]["C0"]["measures"]["ALIGNN"]["joint"],c0[m]["C2"]["measures"]["ALIGNN"]["joint"]) for m in ARMS]),"",
         f"裸指针 Top1/Top3 为 {100*sum(x['top1'] for x in ptr)/sum(x['n'] for x in ptr):.2f}% / {100*sum(x['top3'] for x in ptr)/sum(x['n'] for x in ptr):.2f}%。"
         f"候选分布熵 {sum(x['entropy_sum'] for x in ptr)/sum(x['n'] for x in ptr):.4f}。"
         "PRA 在 C2 之前改变概率。C2 仍生成同一合法集合。长距离整体略降，无法据此把结构改善归因为更准的长距离引用。",
         "", "[归因、每组成及样本清单](../manifests/P92_historical_attribution.json)。"]
    (ROOT/"reports/P93_historical_PRA_attribution.md").write_text("\n".join(txt)+"\n")
    dump(ROOT/"manifests/P92_historical_attribution.json",
        dict(study=result,pairs=raw,selected_models=keys,teacher=frozen,four_target_source=str(ref),four_target_sha=sha(ref),
             c0_c2=c0))
    print("P92 historical funnel verified against frozen catalogue; no sampling or training",flush=True)


if __name__=="__main__":
    main()
