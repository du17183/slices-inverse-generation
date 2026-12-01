"""Paired generator uncertainty, independent training-group inference, and P80 reports."""
import csv
import math
from pathlib import Path
import statistics

import numpy as np
from scipy.stats import t as student

from common80 import ARMS, BOOT, BOOT_SEED, GROUPS, GPU, OUT, P79, SETTINGS, STEPS, dump, method, read, sha, train_seed, training
from lease80_dual import CARDS
from panel80 import phase_manifest, phase_roster

COMPARE={
    "LoRA25−Full25":("2","1"),
    "LoRA25−Full100":("2","3"),
    "Full25−Full100":("1","3"),
    "LoRA25−Frozen":("2","F0"),
    "LoRA25−Frozen T1.08":("2","F1"),
}
METRICS=("novel","joint","reasonable","unique","hits")
PROXIES=("ALIGNN","P0")


def write(name,lines):
    (OUT/"reports"/f"P80_{name}.md").write_text("\n".join(lines)+"\n")


def f(x,d=2):
    return "—" if x is None else f"{x:.{d}f}"


def delta(x):
    return "—" if x is None else f"{x:+.2f}"


def ci(q):
    return "—" if q is None else f"[{q[0]:+.2f}, {q[1]:+.2f}]"


def bounds(x):
    return np.quantile(x,[.025,.975]).tolist()


class Panel:
    def __init__(self,name):
        self.name=name
        root=OUT/name
        self.metrics=read(root/"analysis/metrics.json")
        self.cases=phase_manifest(name)
        self.roster=phase_roster(name)
        self.tapes=np.load(root/"analysis/boot_tapes.npz",allow_pickle=False)
        assert set(self.metrics)==set(self.cases)

    def difference(self,a,b,proxy,metric):
        x=self.metrics[a]["metrics"][proxy][metric]
        y=self.metrics[b]["metrics"][proxy][metric]
        diff=x-y
        tape=self.tapes[f"{a}/{proxy}/{metric}"]-self.tapes[f"{b}/{proxy}/{metric}"]
        assert tape.shape==(BOOT,)
        return diff,tape


def paired(panel,index,a,b,proxy,metric):
    items=[]
    raw=[]
    for group in GROUPS:
        aa=a if a.startswith("F") else f"{group}{a}"
        bb=b if b.startswith("F") else f"{group}{b}"
        if aa not in index or bb not in index:
            items.append(None)
            continue
        ka,kb=index[aa],index[bb]
        d,tape=panel.difference(ka,kb,proxy,metric)
        items.append(dict(group=group,delta_pp=d,raw95=bounds(tape),centered95=bounds(tape-tape.mean()+d)))
        raw.append(tape)
    if any(q is None for q in items):
        return dict(groups=items,n_groups=len(raw),mean_pp=None,sd_pp=None,positive_groups=None,
                    training95=None,common_requests95=None,hierarchical_raw95=None,hierarchical_centered95=None)
    x=np.asarray([q["delta_pp"] for q in items])
    mat=np.asarray(raw)
    center=mat-mat.mean(axis=1,keepdims=True)+x[:,None]
    m=float(x.mean())
    s=float(x.std(ddof=1))
    critical=float(student.ppf(.975,df=2))*s/math.sqrt(3)
    rng=np.random.default_rng(BOOT_SEED+1)
    groups=rng.integers(0,3,(3,BOOT))
    indices=np.arange(BOOT)[None,:]
    hierarchical=mat[groups,indices].mean(axis=0)
    hierarchical_centered=center[groups,indices].mean(axis=0)
    return dict(groups=items,n_groups=3,mean_pp=m,sd_pp=s,positive_groups=int((x>0).sum()),
                training95=[m-critical,m+critical],common_requests95=bounds(center.mean(axis=0)),
                hierarchical_raw95=bounds(hierarchical),hierarchical_centered95=bounds(hierarchical_centered-hierarchical_centered.mean()+m))


def contrasts(panel,index,comparisons=COMPARE):
    return {name:{p:{m:paired(panel,index,*ab,p,m) for m in METRICS} for p in PROXIES}
                 for name,ab in comparisons.items()}


def train_rows(jobs):
    results={}
    by_lease={}
    for a in ARMS:
        totals=sum(q["wall_s"] for q in jobs if q["work"]==["train80.py",a])
        by_lease[a]=totals
        assert totals>0
        fdir=OUT/"training"/a
        q=read(fdir/"done.json")
        par=read(fdir/"parameters.json")
        original,order=training(a)
        log={}
        import json
        for line in (fdir/"updates.jsonl").read_text().splitlines():
            r=json.loads(line)
            log[r["step"]]=r
        assert sorted(log)==list(range(1,2001))
        lengths=np.array([len(r["ids"])-1 for r in original])
        out={}
        for step in STEPS:
            state=read(fdir/f"resources_{step}.json")
            v=state["totals"]
            tape=order[:step].ravel()
            repetitions=np.bincount(tape,minlength=len(original))
            assert len(tape)==v["exposures"] and lengths[tape].sum()==v["tokens"]
            assert np.maximum(lengths[tape]-1,0).sum()==v["auxiliary_tokens"]
            group_names=("condition","other_native","lora","k2_auxiliary")
            group_counts={x:sum(y["elements"] for y in par.values() if y["group"]==x and y["trainable"]) for x in group_names}
            item=dict(arm=a,group=f"S{a[0]}",seed=train_seed(a),method=method(a),step=step,
                    labels=len(original),distinct_exposed=int((repetitions>0).sum()),
                    min_draws=int(repetitions.min()),max_draws=int(repetitions.max()),
                    median_draws=float(np.median(repetitions)),tokens=v["tokens"],auxiliary_tokens=v["auxiliary_tokens"],
                    exposures=v["exposures"],event_s=v["gpu_event_s"],step_wall_s=v["step_wall_s"],
                    to_snapshot_s=state["wall_to_checkpoint_s"],gpu_lease_h=totals/3600,
                    peak_alloc_gib=state["peak_allocated"]/2**30,peak_reserved_gib=state["peak_reserved"]/2**30,
                    checkpoint_mib=(fdir/f"step_{step}.pt").stat().st_size/2**20,
                    total_parameters=sum(q["elements"] for q in par.values()),trainable=q["trainable"],
                    group_counts=group_counts,validation_nll=read(fdir/f"validation_{step}.json")["nll"],
                    latest_main_ce=log.get(step,{}).get("generation"),latest_k2_ce=log.get(step,{}).get("auxiliary"))
            out[str(step)]=item
        results[a]=out
    return results,by_lease


def table(rows):
    lines=["| 比较 | S1 Δ pp 和 95% CI | S2 Δ pp 和 95% CI | S3 Δ pp 和 95% CI | 三组均值 pp | SD pp | 训练组 95% CI | 分层 95% CI | 正向组数 |",
           "|---|---|---|---|---:|---:|---|---|---:|"]
    for label,q in rows:
        per=["—" if r is None else f"{delta(r['delta_pp'])} {ci(r['centered95'])}" for r in q["groups"]]
        lines.append(f"| {label} | {' | '.join(per)} | {delta(q['mean_pp'])} | {f(q['sd_pp'])} | {ci(q['training95'])} | {ci(q['hierarchical_centered95'])} | {f(q['positive_groups'],0)} |")
    return lines


def above(q,target):
    return q["training95"] is not None and q["training95"][0]>target and q["hierarchical_centered95"][0]>target


def adverse(q,target):
    return q["training95"] is None or q["training95"][1]<target or any(
        v is not None and v["centered95"][1]<target for v in q["groups"])


def margin(q,threshold):
    return all(z is not None and z["delta_pp"]>=threshold-1e-9 for z in q["groups"])


def assess(primary,aux,event_comparable):
    resource_low=primary["LoRA25−Full25"]
    full=primary["LoRA25−Full100"]
    ref=primary["LoRA25−Frozen T1.08"]
    full_plain=primary["Full25−Full100"]
    nov=resource_low["ALIGNN"]["novel"]
    clean=(nov["mean_pp"]>=3 and nov["positive_groups"]==3 and
           not adverse(resource_low["ALIGNN"]["joint"],-2) and not adverse(resource_low["P0"]["joint"],0))
    h1=bool(clean and above(nov,0))
    full_ni=above(full["ALIGNN"]["joint"],-2) and margin(full["ALIGNN"]["novel"],-5) and not adverse(full["P0"]["joint"],0)
    plain_ni=above(full_plain["ALIGNN"]["joint"],-2) and margin(full_plain["ALIGNN"]["novel"],-5) and not adverse(full_plain["P0"]["joint"],0)
    independent=resource_low["ALIGNN"]["joint"]["training95"][0]>0
    h2=full_ni and independent
    eq_deficit=[q["LoRA25−Full25"]["ALIGNN"]["joint"] for k,q in aux.items() if k.startswith("clock")]
    step_deficit=[q["LoRA25−Full25"]["ALIGNN"]["joint"] for k,q in aux.items() if k.startswith("step")]
    both_clocks=len(eq_deficit)==2 and all(q["training95"] and q["training95"][1]<0 for q in eq_deficit)
    matched_learning=any(q["training95"] and q["training95"][1]<0 for q in step_deficit)
    competitive=full["ALIGNN"]["joint"]["mean_pp"]>=-2 and ref["ALIGNN"]["joint"]["mean_pp"]>=-2
    h3=bool(h1 and competitive and both_clocks and matched_learning and event_comparable)
    reference_ok=not adverse(ref["ALIGNN"]["joint"],-2) and not adverse(ref["P0"]["joint"],0)
    conditional=bool(clean and reference_ok and (not full_ni or both_clocks))
    verdict="GO" if h3 else "CONDITIONAL GO" if conditional or (h2 and reference_ok) else "STOP"
    next_method="LoRA+" if h3 or (conditional and h1 and both_clocks and matched_learning and event_comparable) else None
    return dict(verdict=verdict,H1=h1,H2=h2,H3=h3,conditional=conditional,
                full_ni=full_ni,full25_ni=plain_ni,independent_data_signal=independent,
                both_clocks_worse=both_clocks,matched_step_worse=matched_learning,competitive=competitive,
                reference_ok=reference_ok,event_comparable=event_comparable,next_method=next_method)


def build_training_report(receipts,jobs,checkpoint_choices,data):
    lines=["# P80 数据与训练账本","",
           "| 组 | 种子 | D25 抽样种子 | 样本顺序种子 | 唯一标注结构 | 不同组成 | 形成能中位数 | SLICES 长度中位数 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group,q in data["data"].items():
        lines.append(f"| {group} | {q['train_seed']} | {q['sample_seed']} | {q['tape_seed']} | 462 | {q['composition_count']} | {q['energy_quantiles'][2]:.4f} | {q['length_quantiles'][2]:.0f} |")
    lines+=["","重叠率以 462 个结构为分母。","",
            "| 配对 | 共同结构 | 重叠率 | Jaccard |","|---|---:|---:|---:|"]
    for pair,q in data["overlap"].items():
        lines.append(f"| {pair} | {q['n']} | {100*q['of_462']:.2f}% | {100*q['jaccard']:.2f}% |")
    lines+=["","所有 D25 共同起点为预训练模型，只有对应组 462 个结构进入更新。三组训练切换了训练种子与数据子集。共同训练数据源及 P79 固定秩实现按历史 SHA 核验。","",
            "| 组 | 方法 | 步数 | 入选 | 样本曝光 | 不同结构 | 重复中位 | 主 Token | K2 Token | 验证 NLL | 主 CE / K2 CE | CUDA 秒 | 记录点墙钟秒 | allocated/reserved GiB | 快照 MiB |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|"]
    for a,track in receipts.items():
        for step,q in track.items():
            sel="✓" if int(step)==checkpoint_choices[a]["step"] else ""
            lines.append(f"| {q['group']} | {q['method']} | {step} | {sel} | {q['exposures']:,} | {q['distinct_exposed']:,} | {q['median_draws']:.0f} | {q['tokens']:,} | {q['auxiliary_tokens']:,} | {q['validation_nll']:.5f} | {f(q['latest_main_ce'],4)} / {f(q['latest_k2_ce'],4)} | {q['event_s']:.3f} | {q['to_snapshot_s']:.3f} | {q['peak_alloc_gib']:.2f}/{q['peak_reserved_gib']:.2f} | {q['checkpoint_mib']:.3f} |")
    lines+=["","| 臂 | 方法 | 可训练参数 / 总参数 | 可训练占比 | LoRA 参数 | 辅助块参数 | 整臂持卡 GPU·h |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for a,v in receipts.items():
        q=v["2000"]
        lines.append(f"| {a} | {q['method']} | {q['trainable']:,} / {q['total_parameters']:,} | {100*q['trainable']/q['total_parameters']:.2f}% | {q['group_counts']['lora']:,} | {q['group_counts']['k2_auxiliary']:,} | {q['gpu_lease_h']:.6f} |")
    lines+=["","| 阶段 | 持卡 GPU·h |","|---|---:|"]
    part={}
    for j in jobs:
        work=j["work"]
        if work[0]=="dual80.py":
            label=work[-1] if work[1]=="run" else "dual_calibration"
        else:
            label=work[1] if work[0]=="inference80.py" or work[1]=="benchmark" else "train"
        part[label]=part.get(label,0)+j["wall_s"]/3600
    lines.extend(f"| {label} | {h:.6f} |" for label,h in part.items())
    lines+=["",f"合计 {sum(part.values()):.6f} GPU·h。当前 GPU 阶段时间包含模型加载、存盘或验证等持卡开销。GPU 同步时间包含优化器更新、反向传播、梯度裁剪和主辅前向，记录点墙钟与完整持卡分别报告。峰值显存为本进程分配器数据。",
            "",
            "[训练账本 JSON](../manifests/training_receipts.json) · [数据与种子锁](../manifests/data_lock.json) · [持卡账本](../logs/gpu_budget.json)"]
    write("data_split_and_training",lines)


def checkpoint_report(selection):
    lines=["# P80 普通早停","",
           f"开发 Frozen 严格库外率减 5 pp 后的入围线为 {selection['minimum_novel_pp']:.2f}%。"
           "同一批新请求、同一结构护栏和相同时间并列规则用于九个训练运行。选定权重 SHA 在独立正式请求生成前封存。","",
           "| 臂 | 步数 | 严格库外 % | ALIGNN 联合 % | CUDA 秒 | 入围 | 入选 |",
           "|---|---:|---:|---:|---:|---|---|"]
    for arm,group in selection["all_candidates"].items():
        best=selection["selected"][arm]
        for v in group:
            lines.append(f"| {arm} | {v['step']} | {v['novelty']:.2f} | {v['joint']:.2f} | {v['gpu_event_s']:.3f} | {'是' if v['passed'] else '否'} | {'✓' if best['step']==v['step'] else ''} |")
    lines+=["","[选步收据及逐权重 SHA](../manifests/selection.json) · [开发请求](../manifests/dev_requests.json) · [独立正式请求](../manifests/test_requests.json)"]
    write("checkpoint_selection",lines)


def generation_report(test,owners,primary,choices,train):
    n=len(test.roster)
    lines=["# P80 独立 C2 结果","",
           f"每个正式模型 {n} 条新请求，{n//20} 个配对生成批。所有失败保留在分母。两个 Frozen 物理结果各产生一次，共享到三组比较。"
           "新颖比例只相对预定库。MAE 按属性可测的合理结构，几何距离按合理唯一结构计算。两套代理评估同一形成能目标 −1.00±0.35 eV/atom。",
           "",
           "| 组 | 方法 | 标注结构 | Step | 合理 % | 合理唯一 % | 严格库外 % | 扩展库外 % | ALIGNN 联合 % | P0 联合 % | ALIGNN/P0 命中 % | ALIGNN/P0 覆盖 % | ALIGNN/P0 MAE | 已曝光训练集匹配 % | 重复 % | 几何距离 | GPU 解码秒 | CPU worker 秒 |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|"]
    csvrows=[]
    for a,k in owners.items():
        q=test.metrics[k]
        p,z=q["metrics"]["ALIGNN"],q["metrics"]["P0"]
        group="Shared" if a.startswith("F") else f"S{a[0]}"
        title={"F0":"Frozen","F1":"Frozen T1.08"}[a] if group=="Shared" else method(a)
        step=0 if group=="Shared" else choices[a]["step"]
        data=0 if group=="Shared" else train[a][str(step)]["labels"]
        lines.append(f"| {group} | {title} | {data} | {step} | {p['reasonable']:.2f} | {p['unique']:.2f} | {p['novel']:.2f} | {p['expanded_novel']:.2f} | {p['joint']:.2f} | {z['joint']:.2f} | "
            f"{p['hits']:.2f}/{z['hits']:.2f} | {100*p['valid']/n:.2f}/{100*z['valid']/n:.2f} | {f(p['mae'],4)}/{f(z['mae'],4)} | {q['exposed_matches_pct']:.2f} | {q['duplicate_pp']:.2f} | {f(q['diag']['geometry_mean'],4)} | {q['gpu_decode_s']:.2f} | {q['cpu_worker_s']:.2f} |")
        csvrows.append(dict(group=group,arm=a,method=title,checkpoint_step=step,labels=data,n_requests=n,
                    reasonable_pp=p["reasonable"],unique_pp=p["unique"],strict_novel_pp=p["novel"],expanded_novel_pp=p["expanded_novel"],
                    ALIGNN_joint_pp=p["joint"],P0_joint_pp=z["joint"],ALIGNN_hit_pp=p["hits"],P0_hit_pp=z["hits"],
                    ALIGNN_coverage_pct=100*p["valid"]/n,P0_coverage_pct=100*z["valid"]/n,ALIGNN_mae=p["mae"],P0_mae=z["mae"],
                    exposed_match_pct=q["exposed_matches_pct"],repeated_pct=q["duplicate_pp"],geometry=q["diag"]["geometry_mean"],
                    decode_s=q["gpu_decode_s"],cpu_worker_s=q["cpu_worker_s"],sha256=test.cases[k]["sha256"],case=k))
        if group!="Shared":
            t=train[a][str(step)]
            csvrows[-1].update(train_exposures=t["exposures"],train_tokens=t["tokens"],cuda_train_s=t["event_s"],
                            trainable=t["trainable"],checkpoint_mib=t["checkpoint_mib"],full_run_gpu_lease_h=t["gpu_lease_h"],
                            selected_snapshot_wall_h=t["to_snapshot_s"]/3600,peak_alloc_gib=t["peak_alloc_gib"],peak_reserved_gib=t["peak_reserved_gib"])
    lines+=["","## 主要配对差与三组平均",""]
    rows=[]
    for k in COMPARE:
        for proxy,metric in (("ALIGNN","novel"),("ALIGNN","joint"),("P0","joint")):
            rows.append((f"{k} {proxy} {metric}",primary[k][proxy][metric]))
    lines+=table(rows)
    lines+=["","## 两个主要正式比较的原始百分位区间","",
            "| 对照 | S1 95% CI | S2 95% CI | S3 95% CI | 分层 95% CI |","|---|---|---|---|---|"]
    for k,me in (("LoRA25−Full25","novel"),("LoRA25−Full100","joint")):
        q=primary[k]["ALIGNN"][me]
        per=" | ".join(ci(r["raw95"]) for r in q["groups"])
        lines.append(f"| {k} {me} | {per} | {ci(q['hierarchical_raw95'])} |")
    lines+=["","上表主比较使用请求组中心化区间，原始百分位和完整结果另存。模型级区间使用三组组合平均与 df=2 的 t 区间。分层结果同时保留共同请求批和共享 Frozen，引述时需说明这是仅三个训练组的敏感性分析。",
         "",
         "[完整配对统计](../manifests/paired_results.json) · [逐臂 JSON](../test/analysis/metrics.json) · [逐臂 CSV](P80_experiment_summary.csv) · [CPU 重构收据](../test/reconstruction/formal_receipt.json) · [冻结 ALIGNN 收据](../test/evaluators/receipt_80.json)"]
    write("independent_generation_results",lines)
    names=list(dict.fromkeys(k for r in csvrows for k in r))
    with (OUT/"reports/P80_experiment_summary.csv").open("w",newline="") as output:
        writer=csv.DictWriter(output,names)
        writer.writeheader()
        writer.writerows(csvrows)


def auxiliary_analysis(dev,eq,lock):
    exposure={}
    equal={}
    quality={}
    # The fixed developmental checkpoints provide a prespecified auxiliary learning-curve readout.
    comparisons={k:v for k,v in COMPARE.items() if not v[1].startswith("F")}
    for step in lock["common_steps"]:
        keys={a:f"{a}s{step:04d}" for a in ARMS}
        exposure[f"step{step}"]=contrasts(dev,keys,comparisons)
        for g in GROUPS:
            for metric in ("tokens","exposures"):
                assert dev.cases[keys[f"{g}1"]][metric]==dev.cases[keys[f"{g}2"]][metric]
    ea=read(OUT/"manifests/equal_arms.json")
    for wall,keys in ea["clock_cases"].items():
        equal[f"clock{wall}"]=contrasts(eq,keys,comparisons)
    for wall,keys in ea["clock_cases"].items():
        quality[wall]={a:abs(eq.cases[k]["gpu_event_s"]/float(wall)-1) for a,k in keys.items()}
    equivalent_clock=len(quality)==2 and not ea["missing"] and all(
        len(q)==9 and max(q.values())<=lock["tol_relative"] for q in quality.values())
    return exposure|equal,quality,equivalent_clock,ea


def auxiliary_report(dev,eq,lock,aux,event_valid,clocks,clock_err,train):
    lines=["# P80 等曝光与等时对照","",
       f"同卡短基准为每个方法 12 步，剔除两步预热后锁定 {lock['clock_s'][0]} 与 {lock['clock_s'][1]} 秒预算。"
       f"时钟位置核验结果为 {'PASS' if event_valid else 'INCONCLUSIVE'}。"
       "共有一个物理 GPU，时间包含共享环境中的排队与同步。单步耗时差与每步学习效率分开解释。","",
        "| 侧面 | 组 | 方法 | 实际步数 | 样本曝光 | 主 Token | CUDA 秒 | 严格库外 % | ALIGNN 联合 % | P0 联合 % |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for step in lock["common_steps"]:
        for a in ARMS:
            k=f"{a}s{step:04d}"
            q=dev.cases[k]
            r=dev.metrics[k]["metrics"]
            lines.append(f"| 曝光 Step{step} | S{a[0]} | {method(a)} | {step} | {q['exposures']} | {q['tokens']} | {q['gpu_event_s']:.3f} | {r['ALIGNN']['novel']:.2f} | {r['ALIGNN']['joint']:.2f} | {r['P0']['joint']:.2f} |")
    for wall,keys in clocks["clock_cases"].items():
        for a,k in keys.items():
            q=eq.cases[k]
            r=eq.metrics[k]["metrics"]
            lines.append(f"| 等时 {wall} s | S{a[0]} | {method(a)} | {q['step']} | {q['exposures']} | {q['tokens']} | {q['gpu_event_s']:.3f} | {r['ALIGNN']['novel']:.2f} | {r['ALIGNN']['joint']:.2f} | {r['P0']['joint']:.2f} |")
    if clocks["missing"]:
        lines+=["",f"未到达时间点的臂为 {clocks['missing']}，等时不能放行。"]
    lines+=["","## 与同数据 Full-K2 对照",""]
    lines+=table([(f"{name} LoRA25−Full25 ALIGNN joint",z["LoRA25−Full25"]["ALIGNN"]["joint"]) for name,z in aux.items()])
    lines+=["","等曝光直接读取预先指定的开发检查点，属于探索性学习曲线。等时使用单独新请求。两者均按批配对，对因果的训练阶段解释受独立训练组规模限制。",
       "",
       "| 方法 | GPU0 基准更新中位秒 | allocated GiB | reserved GiB | 九个真实训练运行的对应累计 CUDA 秒 |",
       "|---|---:|---:|---:|---|"]
    b=read(OUT/"manifests/benchmark.json")
    for k in ("11","12","13"):
        q=b[k]
        observed=", ".join(f"{train[f'{g}{k[1]}']['2000']['event_s']:.2f}" for g in GROUPS)
        lines.append(f"| {method(k)} | {lock['train_median_event_s'][k]:.5f} | {q['allocated_bytes']/2**30:.2f} | {q['reserved_bytes']/2**30:.2f} | {observed} |")
    lines+=["","[等时锁](../configs/compute_lock.json) · [配对比较](../manifests/paired_results.json) · [设备与邻居快照](../logs/gpu_observations.jsonl)"]
    write("equal_exposure_and_compute",lines)


def efficiency_report(primary,selection,train,status):
    lines=["# P80 数据效率与运行成本","",
       f"使用 {462/1847:.2%} 的标注微调池，减少 {1847-462:,} 个标注结构。"
       "入选模型的有效训练量见实际曝光和同步时间。非劣效预设 −2 pp 并参考三个训练组合。",
       "",
       "| 组 | 方法 | 标注 | Step | 样本曝光 | 不同结构 | 训练 CUDA 秒 | 到入选点持卡墙钟估计 GPU·h | 整条训练真实持卡 GPU·h | allocated / reserved GiB | 可训练参数 | 权重 MiB |",
       "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for a,z in selection.items():
        q=train[a][str(z["step"])]
        lines.append(f"| S{a[0]} | {method(a)} | {q['labels']} | {z['step']} | {q['exposures']:,} | {q['distinct_exposed']:,} | {q['event_s']:.2f} | {q['to_snapshot_s']/3600:.6f} | {q['gpu_lease_h']:.6f} | {q['peak_alloc_gib']:.2f} / {q['peak_reserved_gib']:.2f} | {q['trainable']:,} | {q['checkpoint_mib']:.2f} |")
    lines+=["","## 入选 LoRA25 相对同数据 Full25 的时间分解","",
            "| 组 | 更新次数比 | 同步秒/更新比 | 累计同步秒比 |",
            "|---|---:|---:|---:|"]
    for g in GROUPS:
        low,full25=(train[f"{g}{method_id}"][str(selection[f"{g}{method_id}"]["step"])] for method_id in ("2","1"))
        if low["step"] and full25["step"]:
            u=low["step"]/full25["step"]
            c=(low["event_s"]/low["step"])/(full25["event_s"]/full25["step"])
            t=low["event_s"]/full25["event_s"]
            assert abs(u*c-t)<1e-9
            lines.append(f"| S{g} | {u:.3f} | {c:.3f} | {t:.3f} |")
        else:
            lines.append(f"| S{g} | — | — | — |")
    lines+=["","累计时钟比是前两列的乘积。若入选步为 0，实测训练时钟为零，该臂使用冻结回退。阶段时钟受批长与共享负载影响，单步比值属于实际运行对照。"]
    lines+=["","## 标注需求与独立低秩贡献",""]
    q=primary["LoRA25−Full100"]["ALIGNN"]["joint"]
    p=primary["Full25−Full100"]["ALIGNN"]["joint"]
    s=primary["LoRA25−Full25"]["ALIGNN"]["joint"]
    lines+=table([("LoRA25−Full100",q),("Full25−Full100",p),("LoRA25−Full25",s)])
    lines+=["",f"训练组和分层区间下界共同判断。LoRA25 非劣效完整条件{'通过' if status['full_ni'] else '未通过'}，"
         f"普通 Full25 {'通过' if status['full25_ni'] else '未通过'}，独立低秩联合收益条件{'通过' if status['independent_data_signal'] else '未通过'}。",
         "",
         "相同标注结构数的比较可控制数据访问量。同一个数据池在更多更新中被反复使用会增加曝光、Token 和 GPU 时间。较小的适配器权重保留共享预训练基座，存储节省以差分文件为口径。"]
    write("data_efficiency_analysis",lines)


def final_report(primary,extra,choice,train,status,lock,gpu_h,test,owners):
    nov=primary["LoRA25−Full25"]["ALIGNN"]["novel"]
    prop=primary["LoRA25−Full25"]["ALIGNN"]["joint"]
    full=primary["LoRA25−Full100"]["ALIGNN"]["joint"]
    temp=primary["LoRA25−Frozen T1.08"]["ALIGNN"]["joint"]
    ordinary=primary["Full25−Full100"]["ALIGNN"]["joint"]
    pp=lambda q:f"{delta(q['mean_pp'])} pp，训练组 95% CI {ci(q['training95'])}"
    n=len(test.roster)
    group_steps={a:choice[a]["step"] for a in ARMS}
    lo=[train[f"{g}2"][str(group_steps[f"{g}2"])] for g in GROUPS]
    fo=[train[f"{g}1"][str(group_steps[f"{g}1"])] for g in GROUPS]
    fu=[train[f"{g}3"][str(group_steps[f"{g}3"])] for g in GROUPS]
    le=lambda series,k:", ".join(f"{x[k]:,.0f}" for x in series)
    lines=["# P80 复验裁决","",
        f"**{status['verdict']}**。LoRA25−Full25 的严格库外合理唯一率为 {pp(nov)}，正向组数 {nov['positive_groups']}/3。"
        f"同数据 ALIGNN 联合产出差 {pp(prop)}。",
        "",
        f"LoRA25−Full100 的 ALIGNN 联合产出差 {pp(full)}，−2 pp 非劣效合同{'通过' if status['full_ni'] else '未通过'}。"
        f"Full25−Full100 为 {pp(ordinary)}。相对强冻结温度基线为 {pp(temp)}。",
        "",
        f"每正式逻辑臂 {n} 条共同配对请求，三组训练/数据组合给出组级区间。持卡合计 {gpu_h:.6f} GPU·h。",
        "",
        "| 研究目标 | P79 | P80 | 结论 |","|---|---|---|---|",
        f"| 低资源结构生成保持 | +7.4 pp | {pp(nov)} | {'GO' if status['H1'] else '未达 H1'} |",
        f"| 25% 数据达到全量性能 | 非劣效未通过 | {pp(full)} | {'H2 GO' if status['H2'] else '未证独立数据效率'} |",
        f"| 参数效率 | 适配权重与可训练参数更小 | {lo[0]['trainable']:,} / {lo[0]['total_parameters']:,} 训练参数 | 三组共用冻结实现 |",
        f"| 训练计算效率 | 选中步耗时较高 | 时间比较{'可解读' if status['event_comparable'] else 'INCONCLUSIVE'} | {lock['clock_s'][0]} / {lock['clock_s'][1]} 秒配对 |",
        f"| 收敛效率缺陷 | 等时负向信号 | 两等时均有组级负向证据 {'是' if status['both_clocks_worse'] else '否'} | {'H3 GO' if status['H3'] else '未达 H3'} |",
        f"| 第二算法研究价值 | CONDITIONAL GO | {status['verdict']} | 后续候选 {status['next_method'] or '无'} |",
        "",
        "## 18 个问题",
        "",
        f"1. 库外结构差点估计为 {pp(nov)}。结构收益门{'通过' if status['H1'] else '未通过'}，判断使用预先锁定的实际幅度与不确定度。",
        f"2. 三组严格库外差分别为 {', '.join(delta(q['delta_pp']) for q in nov['groups'])} pp。子集和训练种子共同变化。",
        f"3. 同数据主联合产出差为 {pp(prop)}。两代理对照及结构护栏在生成表中并列。",
        f"4. 25% LoRA-K2 与 100% Full-K2 的差为 {pp(full)}。",
        f"5. 训练组合和分层敏感性区间下界均需要大于 −2 pp，完整非劣效合同{'通过' if status['full_ni'] else '未通过'}。",
        f"6. 普通 Full25 的相同非劣效判断{'通过' if status['full25_ni'] else '未通过'}。",
        f"7. 独立低秩数据效率门{'通过' if status['H2'] else '未通过'}。以联合产出对 Full25 及 Full100 的配对证据同时判断。",
        f"8. 相对 Frozen T1.08 的主差为 {pp(temp)}。冻结参照各只生成一次，跨组共享。",
        "9. CSV 保存各入选臂的已曝光参考匹配率。该指标描述与历史库重合，因果记忆需要独立干预。",
        f"10. 三组入选 LoRA25 的曝光数为 {le(lo,'exposures')}，Full25 为 {le(fo,'exposures')}，Full100 为 {le(fu,'exposures')}。",
        f"11. 时钟对照{'有效' if status['event_comparable'] else 'INCONCLUSIVE'}。训练组级区间在两个预置时点{'均支持负向' if status['both_clocks_worse'] else '未一致支持负向'}。",
        f"12. LoRA25 的同卡短基准单步中位数为 {lock['train_median_event_s']['12']*1000:.1f} ms，匹配 Full25 为 {lock['train_median_event_s']['11']*1000:.1f} ms。是否存在每步学习差看等曝光，是否需更多更新看独立选步。",
        f"13. 每组 LoRA25 训练 {lo[0]['trainable']:,} 个参数，差分入选权重大小 {', '.join(f(x['checkpoint_mib']) for x in lo)} MiB，并依赖共同基座。",
        "14. 冻结秩实验与 P79 层级观察不足以识别自适应秩收益。",
        "15. 基准的共同初始化与优化器无法分别识别根因。等曝光差只约束每次更新的学习表现。",
        f"16. 后续唯一候选为 {status['next_method'] or '无'}。",
        "17. 独立算法贡献须通过等算力与旧方法对照证明，证据边界见下一步。",
        f"18. 研究裁决 {status['verdict']}。本轮结果对应固定秩和两套形成能代理。",
        "",
        "[生成与区间](P80_independent_generation_results.md) · [等时和曝光](P80_equal_exposure_and_compute.md) · [门禁 JSON](../manifests/decision.json)"]
    write("final_decision",lines)
    sequel=["# 后续算法判断","",f"本轮裁决 **{status['verdict']}**。"]
    if status["next_method"]:
        sequel+=["","唯一候选 **LoRA+**。若批准独立 pilot，固定原始权重、rank、K2 任务和同批数据，只调整 A、B 两组的学习率比例。以相同曝光和同步时间下的代理联合产出为主要对照，保持严格库外产出护栏。该机制针对更新效率，和 P80 的谱观察采用不同证据。SLICES 与 K2 下的独立贡献需要消融。",
                   "",
                   "[LoRA+ 原论文](https://proceedings.mlr.press/v235/hayou24a.html)"]
    else:
        sequel+=["","本轮证据未同时满足低资源结构收益、部署竞争力和跨组收敛缺陷的继续条件。保留固定秩、早停和全参数结果，现有数据不足以选定一个低秩初始化、优化器或秩分配算法。"]
    write("next_algorithm_recommendation",sequel)


def run():
    dev=Panel("dev")
    test=Panel("test")
    eq=Panel("equal")
    choices=read(OUT/"manifests/selection.json")
    owners=read(OUT/"manifests/test_arms.json")
    lock=read(OUT/"configs/compute_lock.json")
    jobs=read(OUT/"logs/gpu_budget.json")
    assert all(q["status"] is not None and q["uuid"]==CARDS[q["card"]] for q in jobs)
    assert all(q["card"]==0 for q in jobs if q["work"][0]=="train80.py")
    gpu_h=sum(q["wall_s"] for q in jobs)/3600
    assert 0<gpu_h<=4
    selected=choices["selected"]
    train,cost=train_rows(jobs)
    main=contrasts(test,owners)
    aux,error,eq_valid,clocks=auxiliary_analysis(dev,eq,lock)
    outcome=assess(main,aux,eq_valid)
    dump(OUT/"manifests/training_receipts.json",train)
    dump(OUT/"manifests/paired_results.json",dict(main=main,auxiliary=aux,allocation=lock,clock_relative_errors=error,
       independent_groups=3,bootstrap_draws=BOOT,request_seed=BOOT_SEED,hierarchical_seed=BOOT_SEED+1))
    dump(OUT/"manifests/decision.json",outcome)
    build_training_report(train,jobs,selected,read(OUT/"manifests/data_lock.json"))
    checkpoint_report(choices)
    generation_report(test,owners,main,selected,train)
    auxiliary_report(dev,eq,lock,aux,eq_valid,clocks,error,train)
    efficiency_report(main,selected,train,outcome)
    final_report(main,aux,selected,train,outcome,lock,gpu_h,test,owners)
    print("P80",outcome,"GPU·h",gpu_h,flush=True)


if __name__=="__main__":
    run()
