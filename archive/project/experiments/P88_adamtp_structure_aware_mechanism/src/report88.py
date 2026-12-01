"""Build the frozen mechanism contrasts and the seven-arm audit tables."""
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

from common88 import *
from masks88 import candidates, role_counts

D=ROOT/"manifests"
REPORT=ROOT/"reports"
PROXIES=("ALIGNN","P0")
METRICS=("joint","reasonable","unique","novel")
MIN=CFG["min_effect_pp"]
MARGIN=CFG["quality_ni_margin_pp"]
HYPOTHESES={
    "Entropy selection":("AdaMTP",("RandomMatched","TypeMatchedRandom"),"Structure-Calibrated Adaptive MTP"),
    "Role profile":("TypeMatchedRandom",("RandomMatched",),"Structure-Role Balanced MTP"),
    "Fixed coverage":("FixedCoverage",("TypeMatchedRandom",),"Structure-Role Balanced MTP"),
    "Events and prefix state":("StructureAware",("TypeMatchedRandom","FixedCoverage","AdaMTP"),"Event-Coherent Multi-Token Prediction"),
}
MAIN_PAIRS=(
    ("AdaMTP","RandomMatched"),("AdaMTP","TypeMatchedRandom"),("TypeMatchedRandom","RandomMatched"),
    ("FixedCoverage","TypeMatchedRandom"),("StructureAware","FixedCoverage"),("StructureAware","AdaMTP"),
    ("StructureAware","TypeMatchedRandom"),("StructureAware","K2"),
)

def md(name,body):
    p=REPORT/f"P88_{name}.md"
    t=p.with_suffix(".partial")
    t.write_text(body.rstrip()+"\n")
    t.replace(p)

def table(headers, rows):
    return "\n".join("| "+" | ".join(str(x) for x in v)+" |" for v in (headers,["---"]*len(headers),*rows))

def f(x,n=2):
    return "—" if x is None else f"{x:.{n}f}"

def effect(q):
    if q is None:
        return "—"
    return f"{q['pp']:+.2f} [{q['ci95'][0]:+.2f}, {q['ci95'][1]:+.2f}]"

def run_logs(arm):
    root=ROOT/"training"/arm
    meta=read(root/"done.json")
    assert sha(root/"updates.jsonl")==meta["trace_sha256"] and sha(root/"mask_actual_packed.npy")==meta["mask_sha256"]
    rows=[json.loads(s) for s in (root/"updates.jsonl").read_text().splitlines()]
    assert len(rows)==CFG["updates"] and [r["physical_update"] for r in rows]==list(range(1,1+len(rows)))
    q=[r for r in rows if r["stage"]=="joint"]
    return rows,q,meta

def audit_training(owners):
    verify(D/"A2_trace_freeze.sha256")
    rows={}
    trace={}
    core82=__import__("core82")
    core82.OUT=ROOT
    tape,_=core82.tape(20000,SEED)
    asset=np.load(D/"P88_event_arrays.npz",allow_pickle=False)
    target_roles=asset["roles"]
    lengths=asset["lengths"]
    dsum=np.zeros((2,len(ROLES)),np.int64)
    for ix in tape[:CFG["updates"]-WARM]:
        target,eligible=candidates(target_roles[ix,:int(lengths[ix].max())])
        dsum+=role_counts(eligible,target)
    ledger=read(ROOT/"logs/gpu_budget.json")
    lease=lambda a:sum(q["wall_s"] for q in ledger if q["work"]==["train",a])
    reach={}
    guarantees={}
    base_summary=None
    for arm in owners:
        record,joint,meta=run_logs(arm)
        if arm=="AdaMTP":
            base_summary=record
        roles=np.sum([j["role_counts"] for j in joint],axis=0)
        lat=np.array([j["span_counts"] for j in joint])
        hist=np.sum([j["edge_event_hist"] for j in joint],axis=0)
        result=dict(arm=arm,main=sum(j["main_active_tokens"] for j in joint),aux_warm=sum(r["auxiliary_tokens"] for r in record if r["stage"]=="warm"),
                    aux=lat.sum(axis=0).tolist(),role_count=roles.tolist(),roles_per_span=horizon_pct(roles,dsum if arm in ARMS[2:] else training_capacity(tape,lengths,target_roles)),
                    edge_counts=hist.tolist(),complete_edge_rate=float(hist[3]/hist.sum()),
                    span_p05_p50_p95=np.quantile(lat,(.05,.5,.95),axis=0).tolist(),**meta)
        result["gpu_h"]=lease(arm)/3600
        result["token_rate"]=result["main"]/sum(j["cuda_s"] for j in joint)
        result["whole_training_token_rate"]=result["main"]/lease(arm)
        result["joint_forward_calls"]=sum(j["forward_calls"] for j in joint)
        result["joint_update_backward_calls"]=sum(j["update_backward_calls"] for j in joint)
        rows[arm]=result
        reach[arm]=dict(full=record,joint=joint)
        trace[arm]=[(r["physical_update"],r["detail"]) for r in record if r.get("detail")]
        if arm in ARMS[3:]:
            verify(D/f"P88_mask_plan_{arm}.sha256")
            actual=ROOT/"training"/arm/"mask_actual_packed.npy"
            plan=D/f"P88_mask_plan_{arm}.npy"
            assert np.array_equal(np.load(actual,allow_pickle=False),np.load(plan,allow_pickle=False)),arm
            planned=[json.loads(s) for s in (D/f"P88_mask_plan_{arm}.jsonl").read_text().splitlines()]
            assert len(planned)==len(record)
            for a,b in zip(planned,record,strict=True):
                assert a["span_counts"]==b["span_counts"] and a["role_counts"]==b["role_counts"] and a["edge_event_hist"]==b["edge_event_hist"]
            assert base_summary is not None
            assert all(a["span_counts"]==b["span_counts"] and a["main_active_tokens"]==b["main_active_tokens"] and
                       a["tape_position"]==b["tape_position"] for a,b in zip(base_summary,record,strict=True))
            if arm=="TypeMatchedRandom":
                assert all(a["role_counts"]==b["role_counts"] for a,b in zip(base_summary,record,strict=True))
            if arm=="StructureAware":
                reference=reach["FixedCoverage"]["full"] if "FixedCoverage" in reach else None
                assert reference and all(a["role_counts"]==b["role_counts"] for a,b in zip(reference,record,strict=True))
            guarantees[arm]=dict(n=len(record),per_span_and_main_exact=True,packed_masks_match_plan=True,
                                role_counts_matched_to=("AdaMTP" if arm=="TypeMatchedRandom" else "FixedCoverage" if arm=="StructureAware" else None))
    dump(D/"P88_mask_match_receipt.json",guarantees)
    dump(D/"P88_training_summary.json",rows)
    dump(D/"P88_per_role_loss_and_gradient_probes.json",trace)
    return rows,trace,guarantees

def training_capacity(tape,lengths,roles):
    result=np.zeros((2,len(ROLES)),np.int64)
    for ix in tape:
        t,b=candidates(roles[ix,:int(lengths[ix].max())])
        result+=role_counts(b,t)
    return result

def horizon_pct(values,capacity):
    return [[float(n/d*100) if d else None for n,d in zip(v,c,strict=True)] for v,c in zip(values,capacity,strict=True)]

def snapshot_metrics(owners):
    verify(D/"test_freeze.sha256")
    raw=read(ROOT/"test/analysis/metrics.json")
    records={}
    held=read(D/"P88_heldout_prediction_statistics.json")
    cases=core86.manifest("test")
    rs=core86.roster("test")
    summary=read(ROOT/"test/evaluators/receipt_88.json")
    assert summary["count"]==len(cases)*len(rs) and summary["weights_sha"]=="8cac6193945de611ad9dbfb71b9ebb28a3bdadfd06b9cc409fb34a9c2801e3a6"
    assert read(ROOT/"test/reconstruction/formal_receipt.json")["n"]==summary["count"]
    for arm,key in owners.items():
        case=cases[key]
        path=ROOT/"test/generation"/key
        assert sha(Path(case["path"]))==case["sha256"]
        stream=[x for b in sorted(path.glob("block_*.json")) for x in read(b)["records"]]
        assert [r["request_id"] for r in stream]==[q["request_id"] for q in rs]
        assert all(v["sample_id"].startswith(f"P88:{SEED}:test:{key}:") and v["checkpoint_sha"]==case["sha256"] for v in stream)
        val=raw[key]
        a,b=(val["metrics"][w] for w in PROXIES)
        g=val["graph"]
        n=held[arm]["ntp"]["ALL"]
        records[arm]=dict(training_seed=SEED,method=arm,case=key,n=len(rs),step=case["step"],physical_updates=case.get("physical_updates",0),
            sha256=case["sha256"],reasonable=a["reasonable"],reasonable_unique=a["unique"],common_novel=a["novel"],
            ALIGNN_joint=a["joint"],P0_joint=b["joint"],ALIGNN_MAE=a["mae"],P0_MAE=b["mae"],ALIGNN_coverage=a["coverage"],
            P0_coverage=b["coverage"],train_match_pct=val["own_train_match"],duplicate_pp=val["duplicate_pp"],E2_unique=g["e2_unique"],
            E3_unique=g["e3_unique"],geometry_mean=g["geometry_mean"],validation_nll=n["nll"],validation_accuracy=n["accuracy"],
            teacher_complete_edge_pct=100*held[arm]["complete_teacher_forced_ntp_edges"]/held[arm]["n_edges"],status_counts=val["status_counts"],
            runtime_decode_s=val["decode_s"],runtime_reconstruction_worker_s=val["cpu_worker_s"],
            gpu_eval_peak_gib=read(path/"done.json")["peak_allocated_bytes"]/2**30)
    return records,raw

def contrasts(owners,raw):
    pairs=dict.fromkeys((*MAIN_PAIRS,*((a,b) for a in ARMS[2:] for b in ("MLE","K2"))))
    raw_out={}
    out={}
    with np.load(ROOT/"test/analysis/boot_tapes.npz",allow_pickle=False) as tapes:
        for a,b in pairs:
            if a not in owners or b not in owners:
                continue
            c,d=owners[a],owners[b]
            for p in PROXIES:
                for field in METRICS:
                    k=f"{a}/{b}/{p}/{field}"
                    delta=raw[c]["metrics"][p][field]-raw[d]["metrics"][p][field]
                    t=tapes[f"{c}/{p}/{field}"]-tapes[f"{d}/{p}/{field}"]
                    centered=t-t.mean()+delta
                    assert centered.shape==(CFG["boot_reps"],)
                    out[k]=dict(pp=delta,ci95=np.quantile(centered,(.025,.975)).tolist(),n=CFG["formal_n"],seed=SEED)
                    raw_out[k]=centered
    dump(D/"P88_paired_effects.json",out)
    np.savez_compressed(D/"P88_paired_request_bootstrap.npz",**raw_out)
    return out

def judge(effects,records,fair):
    out={}
    for key,(arm,refs,next_method) in HYPOTHESES.items():
        ref_pairs=[effects.get(f"{arm}/{r}/ALIGNN/joint") for r in refs]
        if any(q is None for q in ref_pairs) or arm not in records or arm=="StructureAware" and arm not in fair:
            out[key]=dict(status="BLOCKED",arm=arm,comparators=refs,next_method=next_method)
            continue
        matched=all(r in fair for r in refs if r in ARMS[3:]) and (arm not in ARMS[3:] or arm in fair)
        guard=[effects[f"{arm}/{z}/ALIGNN/novel"] for z in (*refs,"MLE")]
        p0=[effects[f"{arm}/{z}/P0/joint"] for z in refs]
        k2=effects.get(f"{arm}/K2/ALIGNN/joint")
        mle=effects.get(f"{arm}/MLE/ALIGNN/joint")
        k2_point=bool(k2 and k2["pp"]>=0)
        mle_point=bool(mle and mle["pp"]>=0)
        clear=all(q["pp"]>=MIN and q["ci95"][0]>0 for q in ref_pairs)
        protects_structure=all(q["ci95"][0]>=MARGIN for q in guard)
        protects_p0=all(q["pp"]>=-2 and q["ci95"][1]>=0 for q in p0)
        positive=all(q["pp"]>0 for q in ref_pairs) and any(q["pp"]>=MIN for q in ref_pairs)
        no_reverse=all(q["ci95"][1]>=MARGIN for q in guard) and all(q["ci95"][1]>=0 for q in p0)
        learned=records[arm]["step"]>0
        gates=dict(matched=matched,learned=learned,request_gain=clear,structure=protects_structure,
                   P0=protects_p0,K2_point=k2_point,MLE_point=mle_point)
        if all(gates.values()):
            status="GO"
        elif matched and learned and positive and no_reverse and k2_point and mle_point:
            status="CONDITIONAL GO"
        else:
            status="STOP"
        out[key]=dict(status=status,arm=arm,comparators=refs,weakest_gain=min(q["pp"] for q in ref_pairs),
                    gates=gates,next_method=next_method)
    admitted=[k for k,q in out.items() if q["status"] in ("GO","CONDITIONAL GO")]
    order=("Events and prefix state","Fixed coverage","Entropy selection","Role profile")
    admitted.sort(key=lambda k:(out[k]["status"]!="GO",-out[k]["weakest_gain"],order.index(k)))
    chosen=admitted[0] if admitted else None
    status=out[chosen]["status"] if chosen else "STOP" if any(v["status"]=="STOP" for v in out.values()) else "BLOCKED"
    return dict(status=status,selected=chosen,decisions=out)

def pct_row(s,mode,role,span):
    return s["role_summary"][role]["counts_by_span"][str(span)][mode]

def write_files(owners,train,trace,fair,records,effects,verdict):
    event=read(D/"P88_event_audit.json")
    cpu=read(D/"P88_cpu_contract_tests.json")
    cal=read(D/"P88_cold_calibration_receipt.json")
    ledger=read(ROOT/"logs/gpu_budget.json")
    held=read(D/"P88_heldout_prediction_statistics.json")
    cold=sum(x["wall_s"] for x in ledger if x["work"]==["calibration"])
    cost=sum(x["wall_s"] for x in ledger)
    entropy=read(D/"P88_entropy_role_statistics.json")
    legal=read(D/"P88_legal_entropy_statistics.json")
    cov=entropy["role_summary"]
    legacy=read(PREV/"manifests/adam_role_coverage.json")
    for role in ("V","PERIOD"):
        r=pct_row(entropy,"P87_one_step_role",role,2)
        assert r["kept"]==legacy["valid_counts"][role]["used"][0] and r["eligible"]==legacy["valid_counts"][role]["eligible"][0]
    md("token_role_and_event_audit",f"""# 结构角色、事件与因果边界

已解析 D20000 的 **{event['parsed']}/{event['rows']}** 条。窗口最长 {event['max_len']} 个 NTP 位置，原始冻结数据保存 BOS 与 EOS。每个 SLICES 头部依官方序列解析，节点声明使用元素 Token，边的两端与三轴标签占三个模型 Token。Parser 解析出的端点值和三轴符号逐项与 Tokenizer 核对。

保存固定哈希抽取的 **{event['human_readable']}** 条人工可读审计。每条包含原文、逐 Token 角色、事件编号、EOS 和 padding。全量角色重新对照冻结训练标签。这个核查没有独立人工标注者。保留未知角色和解析错误分类，本批未知 {len(event['unknown'])} 条。

CPU 受测真实批 {cpu['real_batches']} 组，控制掩码重放、原生损失和受测梯度逐位通过。修改未来周期标签的 {cpu['future_period_counterfactuals']} 条反事实在修改到达前得到相同前缀状态和评分。事件、配额及评分只传给用于计算 CE 的标签掩码。网络仍接收冻结 Token、形成能及晶系条件。

[角色 Parquet](../manifests/P88_token_role_manifest.parquet) · [事件 Parquet](../manifests/P88_structural_event_manifest.parquet) · [250 条可读审计](../manifests/P88_human_readable_event_audit.csv) · [评分数组](../manifests/P88_event_arrays.npz)。
""")
    coverage_rows=[]
    for a,r in train.items():
        compact=lambda i:" / ".join(f(r["roles_per_span"][k][i],1) for k in range(2))
        coverage_rows.append([a,r["main"],0,*r["aux"],*(compact(j) for j in range(1,6)),f(100*r["complete_edge_rate"])])
    md("mask_budget_matching","# 每批监督预算核验\n\n"+table(
        ("方法","有效主 Token","t+1 辅助","t+2 辅助","t+3 辅助","节点%","U%","V%","周期%","EOS%","完整边%"),coverage_rows)
       +"\n\n角色保留率按实际目标与各跨度分别列成 t+2 / t+3。表内数量仅联合阶段。所有 Ada 派生臂额外有同样的 50 步辅助头预热。预热掩码、有效主监督和训练样本顺序均核验。K2 的 t+2 是冻结的独立训练对照。完整边覆盖按两个辅助跨度的并集计每条边的三个目标组件。\n\n"+
       table(("控制","已核验批次","跨度、主标签、顺序精确","角色合同"),([a,q["n"],q["per_span_and_main_exact"],q["role_counts_matched_to"] or ("固定配额" if a=="FixedCoverage" else "自由随机")] for a,q in fair.items()))
       +"\n\n[逐批真实掩码与监督账本](../training/) · [A2 封存](../manifests/A2_trace_freeze.sha256) · [匹配回执](../manifests/P88_mask_match_receipt.json)。")
    md("training_results","# 训练及冷校准成本\n\n"+table(
        ("方法","实际更新","联合主 Token","辅助 Token 含预热","CUDA 更新秒","持卡 GPU·h","热峰值 GiB","总持卡主 Token/s"),(
            [a,r["total_updates"],r["main"],sum(r["aux"])+r["aux_warm"],f(r["totals"]["gpu_event_s"]),f(r["gpu_h"],5),f(r["peak_allocated_bytes"]/2**30),f(r["whole_training_token_rate"])] for a,r in train.items()))
       +f"\n\n原模型 FP32 冷校准 {cal['joint_forwards']} 次前向和 {cal['n']:,} 条 D20000，实际持卡 **{cold:.2f} 秒**。CUDA 前向、熵和 H2D event {cal['cuda_forward_entropy_and_h2d_s']:.2f} 秒。主机打包 {cal['cpu_pack_s']:.2f} 秒，深度划分 {cal['cpu_assign_s']:.2f} 秒，写出 {cal['write_s']:.2f} 秒。主机传输等待与 CUDA event 重叠，不相加。冷次 AdaMTP 训练路径合计 {train['AdaMTP']['gpu_h']+cold/3600:.5f} GPU·h。已合法缓存复用时训练为 {train['AdaMTP']['gpu_h']:.5f} GPU·h。A3–A6 为研究控制，掩码构造消耗归为共享冷校准与各臂 CPU 计划。\n\n"
       +"[冷校准回执](../manifests/P88_cold_calibration_receipt.json) · [损失及诊断梯度](../manifests/P88_per_role_loss_and_gradient_probes.json) · [完整资源账本](../logs/gpu_budget.json)。")
    rowlist=[]
    for a in ARMS:
        q=records.get(a)
        if q:
            rowlist.append([a,q["step"],q["n"],*(f(q[x],4 if x.endswith("MAE") or x=="validation_nll" else 2) for x in
                 ("reasonable","reasonable_unique","common_novel","ALIGNN_joint","P0_joint","ALIGNN_MAE","ALIGNN_coverage",
                  "train_match_pct","duplicate_pp","E2_unique","E3_unique","geometry_mean","validation_nll"))])
        else:
            rowlist.append([a,"BLOCKED",*["—"]*14])
    md("generation_results","# 8801 正式 C2 生成\n\n"+table(("方法","联合步","n","合理%","合理唯一%","库外唯一%","ALIGNN 联合%","P0 联合%",
       "ALIGNN MAE","ALIGNN 覆盖%","训练匹配%","重复 pp","E2","E3","几何","NLL"),rowlist)
       +"\n\n所有失败保留，MAE 对有有效预测的合理结构计算，同时报告覆盖。ALIGNN 和 P0 以相同冻结重构端点评价。代理端点不用于训练监督掩码。选回 F0 的结果属于未训练模型。\n\n[正式选步](../manifests/selection.json) · [正式请求](../manifests/test_requests.json) · [完整 CSV](P88_experiment_summary.csv)。")
    out=[]
    for i,n in enumerate(ROLES[:-1]):
        x=cov[n]["full_vocabulary_natural_target"]
        l=legal["roles"][n]
        a=pct_row(entropy,"P87_one_step_role",n,2)
        b=pct_row(entropy,"P88_auxiliary_target_role",n,2)
        c=pct_row(entropy,"P88_auxiliary_target_role",n,3)
        out.append([n,x["n"],f(x["percentiles"][2],4),f(l["legal_entropy"]["percentiles"][2],4) if l["legal_entropy"]["percentiles"] else "—",
                    l["n_empty"],f(100*a["rate"]) if a["rate"] is not None else "—",
                    f(100*b["rate"]),f(100*c["rate"])])
    edge=[[a,f(100*z["complete_teacher_forced_ntp_edges"]/z["n_edges"]),z["n_edges"],
           f(100*z["complete_auxiliary_edges"]/z["auxiliary_edges"]) if z["auxiliary_edges"] else "—",z["auxiliary_edges"]] for a,z in held.items()]
    md("entropy_and_structure_mechanism","# 熵与结构选择机制\n\n"+table(
       ("一步目标角色","全训练位置","全词表熵中位数","C2 合法熵中位数","C2 空支持位置","P87 锚点 t+2 保留%","实际目标 t+2 保留%","实际目标 t+3 保留%"),out)
       +f"\n\n原 P87 的 V 与周期比例已按原口径逐项复核。新冷校准阈值 {cal['threshold']:.8f}，深度差异 {cal['depth_differences']}。历史只存深度数组和阈值。本轮存下重算的逐位置熵。原选择根据相邻熵差与组边界决定。绝对周期熵、训练频数和目标角色偏差必须分别读。原方法没有 C2 合法集合归一化。合法熵为 {legal['rows']} 条固定抽样训练样本上的独立诊断，空合法集合单列。没有将其用于训练。\n\n"
       +table(("方法","教师强制完整边 NTP%","边数","辅助两个 Head 并集正确%","同口径边数"),edge)
       +"\n\n完整边 NTP 要求 U、V 和周期标签三个 argmax 在各自教师前缀中均正确。A6—A5 联合检验事件分组与前缀评分，无法隔离两者各自贡献。\n\n"
       +"[全位置熵](../manifests/P88_cold_calibration.npz) · [位置和目标分层](../manifests/P88_entropy_role_statistics.json) · [独立合法集合熵](../manifests/P88_legal_entropy_statistics.json) · [边和损失诊断](../manifests/P88_heldout_prediction_statistics.json)。")
    def cmp(a,b,p="ALIGNN",m="joint"):
        return effects.get(f"{a}/{b}/{p}/{m}")
    allpairs=list(dict.fromkeys((*MAIN_PAIRS,*((a,b) for a in ARMS[2:] for b in ("MLE","K2")))))
    md("ablation_results","# 核心机制差值\n\n"+table(("比较","ALIGNN pp 和 95% CI","P0 pp 和 95% CI","库外合理唯一 pp 和 95% CI","合理率 pp 和 95% CI"),(
        [f"{a} − {b}",effect(cmp(a,b)),effect(cmp(a,b,"P0")),effect(cmp(a,b,m="novel")),effect(cmp(a,b,m="reasonable"))] for a,b in allpairs))
       +"\n\n同一训练 Seed 的请求批配对、4,000 次集合重算与中心化 95% percentile 区间。区间仅反映当前权重上的请求波动。多项方向对照用于机制筛选。\n\n"
       +"[统计值](../manifests/P88_paired_effects.json) · [对照原始区间样本](../manifests/P88_paired_request_bootstrap.npz)。")
    decisions=verdict["decisions"]
    selected=verdict["selected"]
    roc=decisions[selected] if selected else None
    evs=table(("候选","实际训练臂","必需机制比较","最低差 pp","主要门","裁决"),(
        [p,q["arm"],"/".join(q["comparators"]),f(q.get("weakest_gain"))," / ".join(k for k,ok in q.get("gates",{}).items() if not ok) or "—",q["status"]]
        for p,q in decisions.items()))
    rec=("唯一可提请 P89 的机制为 **"+roc["next_method"]+"**。使用三新的训练 Seed 和独立测试请求。以相同初始化与数据顺序对照 MLE、标准 K2、原 AdaMTP 和最接近的等预算匹配控制。若需要归因事件完整性，采用固定角色配额的事件分组、只按因果状态评分和二者组合对照。"
         if roc else "本轮没有满足 P89 复验准入的机制。关闭当前权重与掩码配置的改进路线，保留 C2 和标准 K2 作为对照。")
    md("next_algorithm_recommendation","# 后续算法取舍\n\n"+evs+"\n\n"+rec+
       "\n\n历史 P45–P55、P83 主要改变未来预测头、目标、任务优化或诊断位置。P88 固定 Ada 头、归一化和逐批监督预算，作用点是训练辅助标签分配。独立贡献仍需要在固定监督下击败直接消融。")
    g=lambda a,b,p="ALIGNN",m="joint":effect(cmp(a,b,p,m))
    stm=[
      "P87 V/周期的历史保留率按原锚点口径复现。按实际辅助目标对齐后的频率在机制表另列。",
      "不同角色熵的分布、合法支持以及计数均可追溯。单一绝对熵排序不足以解释按相邻差切组。",
      f"AdaMTP 与 K2 联合期辅助标签总数分别为 {sum(train['AdaMTP']['aux']):,} 与 {sum(train['K2']['aux']):,}。两方法的跨度与归一化不同。",
      f"AdaMTP − Random-Matched 的 ALIGNN 差为 {g('AdaMTP','RandomMatched')} pp。",
      f"AdaMTP − Type-Matched Random 为 {g('AdaMTP','TypeMatchedRandom')} pp。",
      f"Fixed-Coverage − Type-Matched Random 为 {g('FixedCoverage','TypeMatchedRandom')} pp。角色配额变化同时作用于多种事件。",
      "替换掩码对完整边覆盖和教师强制边准确率的影响见机制表。完整边监督和自由生成可靠性分开判断。",
      "A6 的前缀评分有因果输入测试。A6 对 A5 同时改变事件组与组内选位，无法独立归因前缀评分。",
      f"Structure-Aware − Fixed-Coverage 为 {g('StructureAware','FixedCoverage')} pp。",
      f"Structure-Aware − AdaMTP 为 {g('StructureAware','AdaMTP')} pp。",
      f"上面两个对照的 P0 差分别为 {g('StructureAware','FixedCoverage','P0')} 和 {g('StructureAware','AdaMTP','P0')} pp。",
      f"库外合理唯一率的两个主要护栏分别为 {g('StructureAware','FixedCoverage',m='novel')} 和 {g('StructureAware','AdaMTP',m='novel')} pp。",
      "熵选择与困难标签数的对应由同位置熵与被保留标签分布描述。若无优于随机的生成证据，就不能据此主张因果收益。",
      f"角色覆盖对照 Type-Matched − Random-Matched 为 {g('TypeMatchedRandom','RandomMatched')} pp。周期标签单独效应没有被随机化。",
      f"AdaMTP 完整冷训练成本 {train['AdaMTP']['gpu_h']+cold/3600:.5f} GPU·h，缓存路径 {train['AdaMTP']['gpu_h']:.5f} GPU·h。优势还需要同强基线的结果支持。",
      "可进入三 Seed 复验的候选由下表决定。",
      "单 Seed Pilot 最多支持优先验证具体机制，无法独立确认论文贡献。",
      rec,
    ]
    md("final_decision",f"# P88 · {verdict['status']}\n\n8801 单训练 Seed，完成 {len(train)}/7 个训练臂。设备为 compute-2 的 0、6。实际累计 **{cost/3600:.5f} GPU·h**，上限 4。主要测试每逻辑臂 300 条。\n\n"+
       evs+"\n\n"+"\n".join(f"{i}. {x}" for i,x in enumerate(stm,1))+
       "\n\n[生成结果](P88_generation_results.md) · [掩码匹配](P88_mask_budget_matching.md) · [冷成本](P88_training_results.md) · [核心机制](P88_ablation_results.md)。")
    verdict["gpu_hours"]=cost/3600
    verdict["actual_formal_cases"]=len(set(owners.values()))
    verdict["formal_requests_per_arm"]=CFG["formal_n"]
    dump(D/"P88_final_decision.json",verdict)
    d=runs_csv(records,train)
    p=REPORT/"P88_experiment_summary.csv"
    keys=list(dict.fromkeys(k for r in d for k in r))
    with p.open("w",newline="") as dest:
        w=csv.DictWriter(dest,fieldnames=keys)
        w.writeheader()
        w.writerows(d)
    (ROOT/"README.md").write_text(f"# P88 · {verdict['status']}\n\n[最终裁决](reports/P88_final_decision.md) · [生成与机制](reports/P88_generation_results.md) · [协议](reports/P88_protocol.md)。\n")

def runs_csv(records,train):
    data=[]
    for a in ARMS:
        if a not in records:
            data.append(dict(method=a,status="BLOCKED"))
            continue
        r=records[a].copy()
        r["status_counts"]=json.dumps(r["status_counts"],sort_keys=True)
        q=train[a]
        data.append(r|dict(status="COMPLETE",training_main=q["main"],training_aux_t2=q["aux"][0],training_aux_t3=q["aux"][1],
                           training_aux_warm=q["aux_warm"],training_cuda_s=q["totals"]["gpu_event_s"],training_gpu_h=q["gpu_h"],
                           training_peak_gib=q["peak_allocated_bytes"]/2**30,training_mask_sha256=q["mask_sha256"],source="P88"))
    return data

def run():
    bind_core()
    owners=read(D/"test_owners.json")
    train,trace,fair=audit_training(owners)
    cases,raw=snapshot_metrics(owners)
    results=contrasts(owners,raw)
    judgment=judge(results,cases,fair)
    write_files(owners,train,trace,fair,cases,results,judgment)
    print(judgment,flush=True)

if __name__=="__main__":
    run()
