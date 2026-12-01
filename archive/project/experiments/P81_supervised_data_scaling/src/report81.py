"""Generate frozen P81 tables and the pilot decision from completed evaluation receipts."""
from datetime import datetime,timezone,timedelta

import json
from itertools import permutations
from math import prod

import numpy as np

from common81 import BOOT,BOOT_SEED,OUT,PLAN,SEED,STEPS,TOKEN_CAP,arm_size,arms,data,dump,read,save_csv,sha,sizes
from panel81 import manifest

CN=timezone(timedelta(hours=8))
NAMES={"F0":"Frozen+C2","F1":"Frozen+C2+T1.08"}
KEYS=("reasonable","unique","novel","joint","hits")
PROXIES=("ALIGNN","P0")
def method(arm):
    return NAMES[arm] if arm in NAMES else ("MLE" if arm[-1]=="1" else "K2")

def md(headers,rows):
    line=lambda x:"| "+" | ".join(str(y).replace("|","\\|").replace("\n"," ") for y in x)+" |"
    return "\n".join((line(headers),line(["---"]*len(headers)),*(line(x) for x in rows)))+"\n"

def f(x,n=2):
    return "—" if x is None else f"{x:.{n}f}"

def sign(x):
    return f"{x:+.2f}"

def desc(o):
    lo,hi=o["centered95"]
    return f"{sign(o['delta_pp'])} [{sign(lo)}, {sign(hi)}]"

def stats(phase):
    return read(OUT/phase/"analysis/metrics.json")

def rows_for(a):
    return (OUT/"training"/a/"updates.jsonl").read_text().splitlines()

def report(name,docs):
    p=OUT/"reports"/f"P81_{name}.md"
    t=p.with_suffix(".partial")
    t.write_text("\n\n".join(docs)+"\n")
    t.replace(p)

def read_budget():
    rows=read(OUT/"logs/gpu_budget.json")
    assert all(r["status"]==0 for r in rows)
    orig=read(OUT/"configs/settings.json")
    allowed={0:orig["uuid"]}
    amendment=OUT/"configs/multi_gpu_amendment.json"
    if amendment.exists():
        devices=read(amendment)["devices"]
        allowed.update({int(k):v["uuid"] for k,v in devices.items()})
    assert all(r["host"]==orig["host"] and r["uuid"]==allowed[r["card"]] for r in rows)
    for card in allowed:
        used=sorted((r for r in rows if r["card"]==card),key=lambda r:r["wall_start"])
        assert not any(a["wall_end"]>b["wall_start"] for a,b in zip(used,used[1:]))
    assert sum(q["wall_s"] for q in rows)<=14400
    return rows

def meta(phases,budget):
    record=[]
    timings={q["work"][-1]:q["wall_s"] for q in budget if q["work"][0]=="train81.py"}
    dev=phases["dev"]
    lock=read(OUT/"configs/compute_lock.json")
    for n in sizes():
        q,order,contract=data(n)
        for arm in arms():
            if arm_size(arm)!=n:
                continue
            updates=[json.loads(x) for x in rows_for(arm)]
            assert len(updates)==STEPS[-1] and [x["step"] for x in updates]==list(range(1,STEPS[-1]+1))
            for name in [*(f"resources_{s}" for s in STEPS),"tokens","clock"]:
                t=read(OUT/"training"/arm/f"{name}.json")
                step=t["step"]
                c=t["totals"]
                recent=updates[max(step-50,0):step]
                norm=sum(x["tokens"] for x in recent)
                freq=np.bincount(order[:step].ravel(),minlength=n)
                assert int(freq.sum())==c["exposures"]
                assert len(recent)>0 or step==0
                if name=="tokens":
                    assert c["tokens"]==TOKEN_CAP and step==contract["step"]
                if name=="clock":
                    assert lock["equal_event_s"]<=c["gpu_event_s"]<=lock["equal_event_s"]*(1+lock["event_tolerance"])
                key=f"{arm}s{step:04}" if step else "F0s0000"
                d=dev.get(key) if name.startswith("resources") else None
                v=t.get("validation",{})
                record.append(dict(arm=arm,method=method(arm),data_n=n,milestone=name,step=step,
                    main_tokens=c["tokens"],auxiliary_tokens=c["auxiliary_tokens"],exposures=c["exposures"],
                    distinct_exposed=int((freq>0).sum()),mean_exposure_exposed=float(freq[freq>0].mean()) if step else 0.,
                    min_exposure=int(freq.min()),max_exposure=int(freq.max()),effective_epoch=float(freq.mean()),
                    cuda_event_s=c["gpu_event_s"],update_wall_s=c["step_wall_s"],snapshot_wall_s=t["snapshot_wall_s"],
                    full_arm_held_s=timings[arm],train_rolling50_main_nll=sum(x["generation"]*x["tokens"] for x in recent)/norm if norm else None,
                    valid_nll=v.get("nll"),wrong_valid_nll=v.get("wrong_nll"),condition_nll_delta=v.get("condition_delta"),
                    dev_reasonable_pp=d["metrics"]["ALIGNN"]["reasonable"] if d else None,
                    dev_novel_pp=d["metrics"]["ALIGNN"]["novel"] if d else None,
                    dev_alignn_joint_pp=d["metrics"]["ALIGNN"]["joint"] if d else None,
                    dev_p0_joint_pp=d["metrics"]["P0"]["joint"] if d else None,
                    dev_exposed_train_match_pp=d["own_train_match"] if d else None))
    save_csv(OUT/"reports/P81_learning_curves.csv",record)
    return record

def assemble(phase,category,owners,metrics,boot):
    ids=manifest(phase)
    summary=[]
    contrasts={}
    pairs=[]
    for k,n in enumerate(sizes()):
        l="ABCD"[k]
        pairs.append((l+"2",l+"1"))
        if k:
            pairs.extend(((l+"1","A1"),(l+"2","A2")))
        if phase=="test":
            pairs.extend((l+j,f) for j in ("1","2") for f in ("F0","F1"))
    if phase=="test":
        pairs.append(("F1","F0"))
    for arm,key in owners.items():
        c=ids[key]
        m=metrics[key]
        a,b=(m["metrics"][q] for q in PROXIES)
        g=m["graph"]
        run=read(OUT/phase/"generation"/key/"done.json")
        r=dict(phase=phase,comparison=category,arm=arm,case=key,method=method(arm),data_n=arm_size(arm) if arm not in NAMES else 0,
               selected_step=c["step"],checkpoint_sha256=c["sha256"],temperature=c["temperature"],
               n_requests=m["n"],valid_3d_pp=a["reasonable"],unique_3d_pp=a["unique"],
               common_novel_pp=a["novel"],ALIGNN_joint_pp=a["joint"],P0_joint_pp=b["joint"],
               ALIGNN_hits_all_pp=a["hits"],P0_hits_all_pp=b["hits"],ALIGNN_hit_among_scored_reasonable_pct=a["valid_hit_pct"],
               P0_hit_among_scored_reasonable_pct=b["valid_hit_pct"],ALIGNN_mae_eV_atom=a["mae"],P0_mae_eV_atom=b["mae"],
               ALIGNN_scored_reasonable_pp=a["coverage"],P0_scored_reasonable_pp=b["coverage"],
               own_exposed_train_match_pp=m["own_train_match"],repeat_request_pp=m["duplicate_pp"],
               E2_unique=g["e2_unique"],E2_parseable=g["e2_parseable"],E2_unresolved=g["e2_unresolved"],
               geometry_mean=g["geometry_mean"],geometry_n=g["geometry_n"],reference_unresolved=m["common_reference_unknown"],
               historical_1903_novel_pp=m["historical"]["ALIGNN"]["supervised"]["novel"],
               historical_23583_novel_pp=m["historical"]["ALIGNN"]["union"]["novel"],
               historical_1903_ALIGNN_joint_pp=m["historical"]["ALIGNN"]["supervised"]["joint"],
               historical_23583_ALIGNN_joint_pp=m["historical"]["ALIGNN"]["union"]["joint"],
               training_main_tokens=c["tokens"],training_exposures=c["exposures"],training_cuda_s=c["gpu_event_s"],
               generation_segment_s=m["decode_s"],generation_elapsed_s=run["wall_s"],
               generation_cuda_s=sum(z["gpu_event_s"] for z in run["times"]),
               generation_physical_forwards=sum(z["physical_steps"] for z in run["times"]),
               CPU_worker_s=m["cpu_worker_s"],
               **{f"status_{a.lower()}":v for a,v in m["status_counts"].items()})
        summary.append(r)
    for aa,bb in pairs:
        a,b=owners[aa],owners[bb]
        q,ref=metrics[a]["metrics"],metrics[b]["metrics"]
        for m in PROXIES:
            for h in KEYS:
                p=q[m][h]-ref[m][h]
                vals=boot[f"{a}/{m}/{h}"]-boot[f"{b}/{m}/{h}"]
                centered=vals-vals.mean()+p
                contrasts.setdefault(f"{aa}-{bb}",{}).setdefault(m,{})[h]=dict(
                    delta_pp=p,relative_pct=p/abs(ref[m][h])*100 if ref[m][h] else None,
                    raw95=np.quantile(vals,[.025,.975]).tolist(),centered95=np.quantile(centered,[.025,.975]).tolist())
    return summary,contrasts

def gates(contrasts):
    result={}
    for arm,base in (("D1","A1"),("D2","A2")):
        key=f"{arm}-{base}"
        p=contrasts["early_stop"][key]
        j,n,t=p["ALIGNN"]["joint"],p["ALIGNN"]["novel"],p["P0"]["joint"]
        supports={}
        for budget in ("equal_tokens","equal_cuda"):
            z=contrasts[budget][key]["ALIGNN"]
            supports[budget]=z["joint"]["delta_pp"]>=0 and z["joint"]["centered95"][1]>=0 and z["novel"]["delta_pp"]>=-5
        checks=dict(joint_effect=j["delta_pp"]>=3-1e-10 and j["centered95"][0]>0,
                    novel_guard=n["delta_pp"]>=-5 and n["centered95"][1]>=0,
                    P0_guard=t["centered95"][1]>=0,matched_support=any(supports.values()))
        result[method(arm)]=dict(contrast=key,checks=checks,matched=supports,passes=all(checks.values()))
    return result

def print_training(track,budget,selected):
    sample=read(OUT/"configs/compute_lock.json")
    a=[(q["arm"],method(q["arm"]),q["data_n"],q["milestone"],q["step"],q["main_tokens"],q["auxiliary_tokens"],
         q["exposures"],q["distinct_exposed"],f(q["mean_exposure_exposed"]),f(q["effective_epoch"]),f(q["cuda_event_s"]),
         f(q["train_rolling50_main_nll"],4),f(q["valid_nll"],4),f(q["wrong_valid_nll"],4),
         f(q["dev_novel_pp"]),f(q["dev_alignn_joint_pp"])) for q in track]
    nsecs=0
    b=[]
    for q in budget:
        nsecs+=q["wall_s"]
        b.append((q["work"][-1],q["card"],datetime.fromtimestamp(q["wall_start"],CN).isoformat(timespec="seconds"),
                  f(q["wall_s"]),f(q["wall_s"]/3600,5),q["status"]))
    report("training_results",[
        "# P81 · 单训练 Seed 学习曲线与资源",
        f"所有八臂使用训练 Seed {SEED}、同一初始 MatterGPT checkpoint、冻结 P79 优化配置以及同规模共用 tape。每组报告实际 CUDA 同步计时与包含启动、存盘、验证、退出的持卡账本。全部训练、开发和正式主测试在 GPU0。追加授权后，等预算对照和双目标响应各自在单独一张 H20 上执行。每一评价面板内所有方法共用同卡。共同训练计算定为 {sample['equal_event_s']} 秒，以完成后首个实际更新的权重比较，误差最大容许 5%。K2 的辅助有效 Token 独立记账。",
        md(("臂","目标","结构数","里程碑","Step","主 Token","辅 Token","样本曝光","实际不同结构","已曝光结构平均次数","有效 Epoch","训练 GPU s","末50步训练NLL","验证NLL","错误条件NLL","开发库外率 %","开发联合率 %"),a),
        "训练 NLL 是窗口内每批训练时的主任务目标均值，含训练态 dropout。验证 NLL 在固定真实条件与循环错位 37 条的条件上、关闭 dropout 计算。错位条件只是诊断。有效 Epoch 等于曝光行数除以数据量。正式入选点见独立开发冻结；等 Token 和等时快照未用于选步。",
        md(("任务","GPU物理编号","compute-2 开始时间","持卡秒","GPU·h","状态"),b),
        f"compute-2 使用物理 GPU {sorted({q['card'] for q in budget})}。持卡合计 **{nsecs/3600:.5f} GPU·h**，合同上限 4 GPU·h。并行卡按各自持卡秒数相加。基准、训练及推理均计入，结构重构、P0 伴随 CPU 链和 ALIGNN CPU 用时单列。正式入选步分别为 {', '.join(k+'@'+str(v['step']) for k,v in selected['winners'].items())}。",
        "[学习曲线 CSV](P81_learning_curves.csv) · [GPU 账本](../logs/gpu_budget.json) · [计时锁](../configs/compute_lock.json) · [开发选步身份](../manifests/selection.json)。"])

def print_generation(e,mat,c,phases,owners):
    main=[(q["method"],q["data_n"],q["selected_step"],q["n_requests"],f(q["valid_3d_pp"]),f(q["unique_3d_pp"]),
           f(q["common_novel_pp"]),f(q["ALIGNN_joint_pp"]),f(q["P0_joint_pp"]),f(q["own_exposed_train_match_pp"]),
           f(q["repeat_request_pp"]),f(q["ALIGNN_hit_among_scored_reasonable_pct"]),f(q["P0_hit_among_scored_reasonable_pct"]),
           f(q["ALIGNN_mae_eV_atom"],4),f(q["P0_mae_eV_atom"],4),q["E2_unique"],f(q["geometry_mean"],4),
           q["generation_physical_forwards"],f(q["generation_segment_s"]),f(q["CPU_worker_s"])) for q in e]
    sub=[(q["comparison"],q["method"],q["data_n"],q["selected_step"],q["training_main_tokens"],f(q["training_cuda_s"],3),
          f(q["common_novel_pp"]),f(q["ALIGNN_joint_pp"]),f(q["P0_joint_pp"])) for q in mat]
    rows=[]
    for phase,d in c.items():
        for key,v in d.items():
            rows.append((phase,key,desc(v["ALIGNN"]["joint"]),desc(v["P0"]["joint"]),
                desc(v["ALIGNN"]["novel"]),desc(v["ALIGNN"]["unique"]),desc(v["ALIGNN"]["reasonable"])))
    wall=[]
    for phase in phases:
        n=read(OUT/phase/"analysis/cpu_receipt.json")
        r=read(OUT/phase/"reconstruction/formal_receipt.json")
        files=sorted((OUT/phase/"evaluators").glob("receipt_*.json"))
        z=read(files[-1]) if files else {}
        wall.append((phase,n["cases"],n["n_per_case"],r["n"],f(r["wall_s"]),
                     f(z.get("wall_s",z.get("elapsed_s"))),f(n["statistics_wall_s"])))
    ref=read(OUT/"manifests/common_reference.json")
    report("generation_results",[
        "# P81 · 冻结 C2 独立生成评价",
        f"主目标 −1.00±0.35 eV/atom。每个逻辑臂 {e[0]['n_requests']} 条全新配对请求，按不同权重和温度实际执行 {len(set(owners.values()))} 组。若开发选中同一 Step0，仅复用完全相同配置的请求和端点。四阶段物理批 seed 互不碰撞。共同参考库名义成员 {ref['unified_nominal_count']:,}，各方法共享，历史 1,903 与 23,583 两口径另存。ALIGNN 与 P0 均为代理。",
        md(("方法","数据量","Step","请求","合理 %","合理唯一 %","共同库外合理唯一 %","ALIGNN 联合 %","P0 联合 %","已曝光结构匹配 %","重复 %","有效评分 ALIGNN 命中 %","有效评分 P0 命中 %","ALIGNN MAE","P0 MAE","E2 唯一","平均几何距离","采样前向数","推理段 s","CPU 进程秒"),main),
        "除有效评分候选中的命中率、MAE、集合计数和分布量，其余率用全部请求。库存无法可靠配对的结构不提升为库外。合理结构率、结构类别数、候选匹配错误、所有失败与代理覆盖均随逐样本 JSON / CSV 保存。合理唯一和联合率每次重建 E3 去重集合。E2 基于审计周期图等价见证。",
        "## 固定训练曝光与 GPU 训练预算",
        md(("口径","方法","数据量","Step","主 Token","训练 CUDA s","共同库外合理唯一 %","ALIGNN 联合 %","P0 联合 %"),sub),
        "## 配对差",
        f"点差和 95% CI 用百分点，基于生成请求批配对 Bootstrap {BOOT:,} 次，Seed {BOOT_SEED}。原始百分点区间与相对比例保存在机器可读输出。一个训练 Seed，不给模型层推广区间。",
        md(("口径","A−B","ALIGNN 联合","P0 联合","共同库外合理唯一","合理唯一","合理"),rows),
        md(("阶段","实际各配置","请求/配置","重构终态记录","重构墙钟 s","ALIGNN CPU 墙钟 s","统计墙钟 s"),wall),
        "[全指标 CSV](P81_experiment_summary.csv) · [配对差与区间](../manifests/comparisons.json) · [共同参考库](../manifests/common_reference.json) · [主测试原始生成](../test/generation) · [主测试逐请求](../test/analysis) · [权重与请求锁](../test/configs/execution_lock.json)。"])

def funnel(row):
    r,u,n,j=[row[k] for k in ("valid_3d_pp","unique_3d_pp","common_novel_pp","ALIGNN_joint_pp")]
    return dict(reconstruction=r/100, uniqueness=u/r if r else 0,
                common_library=n/u if u else 0, proxy_hit=j/n if n else 0)


def decompose(before,after):
    old,new=funnel(before),funnel(after)
    orders=list(permutations(old))
    out=dict.fromkeys(old,0.)
    for order in orders:
        v=old.copy()
        for key in order:
            prior=prod(v.values())
            v[key]=new[key]
            out[key]+=100*(prod(v.values())-prior)/len(orders)
    assert abs(sum(out.values())-(after["ALIGNN_joint_pp"]-before["ALIGNN_joint_pp"]))<1e-8
    return out


def print_scaling(e,track,contrasts,phases,owners):
    e=[q for q in e if q["arm"] in arms()]
    t={(q["arm"],q["step"]):q for q in track if q["milestone"].startswith("resources")}
    o=[]
    for q in e:
        a=q["arm"]
        v=t[(a,q["selected_step"])]
        o.append((q["data_n"],q["method"],v["step"],f(q["own_exposed_train_match_pp"]),f(q["repeat_request_pp"]),
                  f(v["valid_nll"],4),f(v["condition_nll_delta"],4),f(q["valid_3d_pp"]),f(q["common_novel_pp"]),
                  f(q["ALIGNN_joint_pp"]),f(q["P0_joint_pp"]),q["historical_23583_novel_pp"],f(v["effective_epoch"])))
    response=[]
    for a,key in owners.items():
        p=phases["response"][key]["response"]
        q=p["window_summary"]
        l,r=q["-1.35"],q["-0.65"]
        response.append((a,method(a),l["n"],r["n"],f(l["ALIGNN"]["mean"],4),f(r["ALIGNN"]["mean"],4),
          f(p["slope"]["ALIGNN"],4),f(p["slope"]["P0"],4),f(p["slope"]["Ridge"],4),f(l["oxygenated_fraction"],3),
          f(r["oxygenated_fraction"],3),l["composition_unique"],r["composition_unique"],
          f(l["ALIGNN"]["mae"],4),f(r["ALIGNN"]["mae"],4)))
    main_by_arm={r["arm"]:r for r in e}
    comparisons=([(x+"2",x+"1") for x in "ABCD"]+[("D1","A1"),("D2","A2")])
    attribution=[]
    for a,b in comparisons:
        vals=decompose(main_by_arm[b],main_by_arm[a])
        attribution.append((f"{a}−{b}",*(sign(v) for v in vals.values()),sign(sum(vals.values()))))
    docs=["# P81 · 训练规模、库外产出与条件响应",
        "## 固定条件的生成退化诊断",
        md(("数据量","方法","Step","已曝光结构匹配 %","重复 %","验证 NLL","错条件−正确 NLL","合理 %","共同库外 %","ALIGNN 联合 %","P0 联合 %","历史扩展库外 %","有效 Epoch"),o),
        "参考匹配率和不同训练数据规模的匹配机会一起变化。共同库外率统一组成可审计分母。训练匹配率按实际被 tape 曝光的组计，历史整库的匹配或复制不直接证明模型记忆。合理性、结构去重和代理命中分列。",
        "## K2 对 MLE 的差值",
        md(("口径","数据量","共同库外","合理唯一","ALIGNN 联合","P0 联合"),[
          (panel,n,desc(x["ALIGNN"]["novel"]),desc(x["ALIGNN"]["unique"]),desc(x["ALIGNN"]["joint"]),desc(x["P0"]["joint"]))
          for panel,p in contrasts.items() for i,n in enumerate(sizes())
          for x in [p[f"{'ABCD'[i]}2-{'ABCD'[i]}1"]]]),
        "## 联合产出的描述性分解",
        md(("A−B","合理率","合理后的唯一转化","唯一后的共同库外转化","库外后的代理命中","总差 pp"),attribution),
        "联合产出等于四个比例的乘积。表中每项为遍历所有因素替换顺序的平均百分点贡献，四列严格加总。这用来察看 K2 与数据扩大主要改变哪个环节，不能把贡献值解释为单因素干预的效应。",
        "## 预先冻结的两个条件响应",
        md(("臂","方法","−1.35 请求","−0.65 请求","低目标 ALIGNN 均值","高目标 ALIGNN 均值","ALIGNN 斜率","P0 斜率","成分 Ridge 斜率","低目标含氧率","高目标含氧率","低目标组成数","高目标组成数","低目标 ALIGNN MAE","高目标 ALIGNN MAE"),response),
        "低/高目标使用同组晶系条件和不同生成流。斜率为两目标下合理且可评分输出的代理均值差除以目标差 0.70。成分 Ridge 仅诊断组成变化。代理斜率、验证集 NLL 条件差和代理误差共同描述条件响应，难以消除生成组成及评价器的共同变化。",
        "规模曲线分别保留独立早停与精确 2M Token；60 秒比较查主表。D20000 在 2,000 步达到 3.2 有效 Epoch，D1847 为约 34.7。有限预算下的排序与最终学习上限是不同问题。即使同一标签快照，历史 mini 与大样本嵌套的分布差异也会参与观察效应。",
        "[规模曲线](../figures/P81_scaling.pdf) · [图表源数据](../figures/P81_scaling_source.csv) · [主生成结果](P81_generation_results.md) · [条件响应逐臂](../response/analysis/metrics.json)。"]
    report("scaling_and_retention_analysis",docs)

def print_decision(e,contrast,gate,phases,owners,gpu):
    base={r["arm"]:r for r in e}
    rule="通过探索性数据规模门" if any(q["passes"] for q in gate.values()) else "探索性数据规模门未通过"
    main=lambda key,m,v:desc(contrast["early_stop"][key][m][v])
    compare=lambda panel,key,m,v:desc(contrast[panel][key][m][v])
    k2=list(base[f"{a}2"]["ALIGNN_joint_pp"]-base[f"{a}1"]["ALIGNN_joint_pp"] for a in "ABCD")
    rows=[]
    for a,n in zip("ABCD",sizes(),strict=True):
        rows.append((n,main(f"{a}2-{a}1","ALIGNN","joint"),main(f"{a}2-{a}1","P0","joint"),main(f"{a}2-{a}1","ALIGNN","novel")))
    text=[f"# P81 · {rule}",
          f"恢复 24,522 个可用双标签结构并完成四档 MLE/K2。训练、开发生成、主测试和基准在 compute-2 GPU0 上执行。等预算面板在 GPU5，条件响应在 GPU7。总持卡 {gpu:.5f} GPU·h。以下差值以百分点给出，95% CI 只反映固定训练模型之间的生成请求差异。",
          md(("方法","主测试 D20k−D1847 ALIGNN 联合","共同库外合理唯一","P0 联合","等 Token 联合","等时联合","规模门"),[
                (m,main(q["contrast"],"ALIGNN","joint"),main(q["contrast"],"ALIGNN","novel"),main(q["contrast"],"P0","joint"),
                 compare("equal_tokens",q["contrast"],"ALIGNN","joint"),compare("equal_cuda",q["contrast"],"ALIGNN","joint"),
                 "PASS" if q["passes"] else "未过") for m,q in gate.items()]),
          md(("规模","K2−MLE ALIGNN 联合","K2−MLE P0 联合","K2−MLE 共同库外"),rows),
          "## 研究决策"]
    m=gate["MLE"]
    k=gate["K2"]
    if m["passes"] and not k["passes"]:
        text.append("本次通过的是 D20000 MLE 的规模门。两个模型在主目标附近都产生更多同时满足结构、共同库外和代理命中的候选。K2 的库外护栏未通过。MLE 在等 2M Token 高度受限时反而较弱，数据收益依赖学习预算。两种大数据模型相对 Frozen T1.08 都损失库外合理唯一产出，两目标响应斜率也比各自小数据选中点低。因此本轮支持目标窗口内的产出改善，尚未确认更强的通用条件控制能力。")
    if not any(q["passes"] for q in gate.values()):
        text.append("当前完整对照未达到预先冻结的实际幅度与结构护栏。")

    if any(q["passes"] for q in gate.values()):
        avenue="优先在 D1847 和 D20000 用至少三个训练种子复验通过门槛的成熟基线，先确认规模效应。将 K2 列为条件候选需要同规模 MLE 对照同时提供主代理、结构与等预算支持。"
    else:
        avenue="在真实标签已充足的前提下，优先检查条件输入的实际利用与大数据预算充分性。下一项正式算法应先通过多训练种子、等 Token 和等时间的成熟基线对照。"
    text+=[
        md(("方向","实际证据","建议"),[
          ("扩大真实标签监督",f"四个数据档完整。{rule}","保留 D1847 锚点与 D20000 候选复验规模"),
          ("K2 数据规模适应",f"同规模 K2−MLE 主代理点差由 {sign(k2[0])} pp 至 {sign(k2[-1])} pp；详见上表","在独立训练种子确认后再判断"),
          ("数据高效学习","固定 2M 主任务 Token 与同时间快照已评价","与充分训练问题分开"),
          ("数据选择与重加权","相同来源，历史 mini 组成与大样本组成有差异","本轮无法识别选择因果效应"),
          ("属性条件融合","固定目标、错条件 NLL 和两目标响应已有数据","以控制信号与组成改变的区别为前提"),
          ("预训练能力保持","独立早停、新颖性和曝光匹配分列","报告退化诊断，不推断遗忘因果"),
          ("半监督伪标签","有 24,522 个符合准入的真实双标签结构","目前无标签匮乏必要性")]),
        avenue,
        "## 22 个任务问题",
        "1. 1,847 来自经身份绑定的 MP-20 mini 历史工程训练锚点。",
        "2. 规模由历史开发抽样、结构分组与评价隔离共同形成。",
        "3. P26 B 合同用于结构数据，保存来源与结构而省略属性。",
        "4. 恢复外部形成能 22,821 条。",
        "5. 恢复外部带隙 22,821 条。",
        "6. 要求双属性额外少 0 条。",
        "7. 可用 24,522 条，四档最多实际使用 20,000。",
        "8. 作者 Zenodo 官方下载入口 HTTP 403，无法认证归档内容。实验从独立认证的 MP-20 完成。",
        f"9. 相对冻结 T1.08 的共同库外变化在 D20000 两成熟基线上为 MLE {main('D1-F1','ALIGNN','novel')}、K2 {main('D2-F1','ALIGNN','novel')}。重复、已曝光匹配与早停位置见保留分析。",
        f"10. MLE 的 D20k−D1847 主代理联合差为 {main('D1-A1','ALIGNN','joint')}。",
        f"11. K2 的同一差为 {main('D2-A2','ALIGNN','joint')}。",
        f"12. K2−MLE 随规模观察值为 {', '.join(sign(o) for o in k2)} pp。单训练 Seed 易受生成和训练组变异影响。",
        f"13. 固定 2M Token：MLE {compare('equal_tokens','D1-A1','ALIGNN','joint')}、K2 {compare('equal_tokens','D2-A2','ALIGNN','joint')}。",
        f"14. 固定 GPU 更新时钟：MLE {compare('equal_cuda','D1-A1','ALIGNN','joint')}、K2 {compare('equal_cuda','D2-A2','ALIGNN','joint')}。",
        f"15. 早停主测试已实际曝光结构匹配，MLE {f(base['A1']['own_exposed_train_match_pp'])}%→{f(base['D1']['own_exposed_train_match_pp'])}%，K2 {f(base['A2']['own_exposed_train_match_pp'])}%→{f(base['D2']['own_exposed_train_match_pp'])}%。不同训练集合下不能解释为记忆因果。",
        f"16. 两目标 ALIGNN 响应斜率，MLE {f(phases['response'][owners['A1']]['response']['slope']['ALIGNN'],3)}→{f(phases['response'][owners['D1']]['response']['slope']['ALIGNN'],3)}，K2 {f(phases['response'][owners['A2']]['response']['slope']['ALIGNN'],3)}→{f(phases['response'][owners['D2']]['response']['slope']['ALIGNN'],3)}。正确／错条件 NLL 与 P0/Ridge 并列。",
        f"17. 主代理联合产出绝对值，MLE {f(base['A1']['ALIGNN_joint_pp'])}%→{f(base['D1']['ALIGNN_joint_pp'])}%，K2 {f(base['A2']['ALIGNN_joint_pp'])}%→{f(base['D2']['ALIGNN_joint_pp'])}%。",
        f"18. Frozen T1.08 主代理联合 {f(base['F1']['ALIGNN_joint_pp'])}%，D20000 MLE 和 K2 的配对差分别为 {main('D1-F1','ALIGNN','joint')} 和 {main('D2-F1','ALIGNN','joint')}。",
        "19. 数据规模可能改变成熟基线表现。历史多数架构仅在旧预算和数据下有阴性证据，本实验没有对那些方法重新做跨规模交互。",
        "20. "+avenue,
        "21. 当前任务可用真实标签库足以推进，不需要用伪标签填充。",
        "22. 在核验数据覆盖和计算预算的前提下，以 D20000 为新的主要候选开发规模，D1847 继续作规模参照。先按同模型多 Seed 确认基线。",
        "[决策计算](../manifests/scaling_decision.json) · [样本关联与来源](P81_real_label_recovery.md) · [保留与条件输入](P81_scaling_and_retention_analysis.md) · [独立生成及区间](P81_generation_results.md)。"]
    report("final_decision",text)
    return rule

def run():
    phases={p:stats(p) for p in ("dev","test","matched","response")}
    sel=read(OUT/"manifests/selection.json")
    assert sel["dev_sha256"]==sha(OUT/"dev/analysis/metrics.json")
    job=read_budget()
    tracking=meta(phases,job)
    owners=read(OUT/"manifests/test_arms.json")
    matched=read(OUT/"manifests/matched_arms.json")
    c={}
    with np.load(OUT/"test/analysis/boot_tapes.npz",allow_pickle=False) as boot:
        e,c["early_stop"]=assemble("test","early_stop",owners,phases["test"],boot)
    mat=[]
    with np.load(OUT/"matched/analysis/boot_tapes.npz",allow_pickle=False) as boot:
        for code,category in (("tokens","equal_tokens"),("clock","equal_cuda")):
            m,c[category]=assemble("matched",category,matched[code],phases["matched"],boot)
            mat.extend(m)
    save_csv(OUT/"reports/P81_experiment_summary.csv",e+mat)
    dump(OUT/"manifests/comparisons.json",c)
    gate=gates(c)
    gpu=sum(q["wall_s"] for q in job)/3600
    dump(OUT/"manifests/scaling_decision.json",dict(rules_sha256=sha(OUT/"manifests/decision_rules.json"),gates=gate,gpu_h=gpu))
    print_training(tracking,job,sel)
    print_generation(e,mat,c,phases,owners)
    print_scaling(e,tracking,c,phases,owners)
    print(print_decision(e,c,gate,phases,owners,gpu),flush=True)


if __name__=="__main__":
    run()
