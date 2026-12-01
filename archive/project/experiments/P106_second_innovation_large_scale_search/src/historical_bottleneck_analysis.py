from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from os.path import relpath
import re
from common106 import *

MISS = "NOT AVAILABLE"
RX = {
    "hypothesis": r"假设|研究目标|We hypothesize",
    "mechanism": r"机制|定义|训练目标|干预|结构改动",
    "comparators": r"对照|比较|baseline",
    "training_seeds": r"训练.?[Ss]eed|training.?seed|[Tt]rain seed",
    "training_budget": r"训练预算|等.[Tt]oken|结构曝光|预算.{0,25}(?:更新|token)|(?:等时|等预算|等算力)",
    "requests": r"请求|自由生成.{0,30}条|generated",
    "primary_metric": r"主终点|主指标|主要终点|主要指标",
    "effects_ci": r"95\s*%|置信区间|Wilcoxon|bootstrap|pp.{0,30}\[",
    "gpu_record": r"(?:GPU[·・ ]?h|实际持卡|GPU小时)",
    "negative_evidence": r"失败原因|未达到|未通过|不足以|不放行|停止|BLOCKED|INCONCLUSIVE",
}

def priority(p):
    n=p.name.lower()
    return (0 if ("decision" in n or "go_stop" in n) and "rules" not in n else
            1 if "prereg" in n or "protocol" in n or "decision_rules" in n else
            2 if re.search(r"summary|result|report|analysis|registration",n) else 3 if n=="readme.md" else 4,str(p))

def decision_rank(p):
    n=p.name.lower()
    if "final" in n and "decision" in n:return 0
    if p.parent.name=="reports" and "decision" in n:return 1
    return 2

def inventory(root):
    result=[]
    for p in root.iterdir():
        if p.is_file() and p.suffix in {".md",".json",".csv",".tsv",""}:
            result.append(p)
        if p.is_dir() and p.name in {"reports","configs","manifests","logs","src","checkpoints","data"}:
            result.extend(x for x in p.iterdir() if x.is_file() and
                          (p.name!="data" or re.search(r"summary|result|aggregate|mechanism",x.name,re.I)))
    return result

def scope(n):
    if n==14:return [ROOT/"reports",*sorted(EXP.glob("baseline_*"))]
    if n==15:return sorted(ROOT.glob("p15_*"))
    if n==23:return []
    return sorted(p for p in EXP.iterdir() if p.is_dir() and re.match(rf"P{n}[A-Z]?_",p.name))

def audit():
    matrix, receipts, assets = [],[],[]
    registrations={}
    for key in ("experiments","reports","checkpoints","configs","manifests","logs","src","scripts"):
        p=ROOT/key
        registrations[key]={"exists":p.is_dir(),"level1":[q.name for q in sorted(p.iterdir())] if p.is_dir() else []}
    dump(D/"historical_scan_scope.json",registrations)
    for n in range(14,106):
        found=scope(n)
        if not found:
            matrix.append(dict(stage=f"P{n}",experiment=MISS,decision="NOT LOCATED",
                               negative_evidence=("发现相邻项目的 P2.3 几何方案，无法核定为本项目 P23" if n==23 else "P85 协议提及 P84；未定位本项目 P84 独立结果或目录")))
            continue
        for group in ([found] if n==14 else [[p] for p in found]):
            files=sorted({f for root in group for f in inventory(root)},key=priority)
            docs=[p for p in files if p.suffix==".md" and p.parent.name!="logs" and priority(p)[0]<=3]
            dec=next(iter(sorted((p for p in docs if priority(p)[0]==0),key=decision_rank)),None)
            if dec is None:dec=next((p for p in docs if p.name in {"baseline_report.md","README.md"}),None)
            details=[(p,i," ".join(line.split())[:330]) for p in docs if p.stat().st_size<1_000_000
                     for i,line in enumerate(p.read_text(errors="replace").splitlines(),1)
                     if line.strip() and not line.lstrip().startswith(("[","| ---"))]
            name="Baseline MatterGPT v4.0.2" if n==14 else group[0].name
            sid=f"P{n}" if n in {14,15,23} else re.match(r"P\d+[A-Z]?",name).group()
            verdict=next((l for f,_,l in details if f==dec and
                          re.search(r"(?<![A-Z])(?:CONDITIONAL GO|GO|STOP|BLOCKED|INCONCLUSIVE|PASS|SUPPORTED)(?![A-Z])",l)),MISS)
            plans=[f for f in docs if priority(f)[0]==1]
            data_docs=[f for f in docs if f!=dec and priority(f)[0]==2]
            rt=dict(stage=sid,experiment=name,paths=[relpath(p,ROOT) for p in group],
                    technical_family=name.split("_",1)[-1].replace("_"," "),decision=verdict,
                    decision_evidence=relpath(dec,ROOT) if dec else MISS,
                    protocol_evidence=[relpath(p,ROOT) for p in plans],
                    continuation="保持旧裁决；P106 不复跑")
            for key,pat in RX.items():
                preferred=plans if key in {"hypothesis","mechanism","comparators","training_budget"} else [dec,*data_docs]
                ranked=sorted(details,key=lambda x:(preferred.index(x[0]) if x[0] in preferred else len(preferred),x[1]))
                chosen=[]
                for f,i,l in ranked:
                    if l.startswith("#") or not re.search(pat,l,re.I):continue
                    if key=="gpu_record" and not re.search(r"实际|合计|总|消耗|持卡|累计|0 GPU",l):continue
                    chosen.append(f"{relpath(f,ROOT)}:{i} {l}")
                    if len(chosen)==2:break
                rt[key]=" | ".join(chosen) if chosen else MISS
            for f in files:
                path=relpath(f,ROOT)
                assets.append(dict(stage=sid,scope=name,path=path,size=f.stat().st_size))
                chosen=(f in docs or f.name in {"SHA256SUMS","FILES_SHA256.csv"} or
                        re.search(r"config|manifest|summary|digest|resource|experiment",f.name,re.I))
                if chosen and f.suffix in {".md",".json",".csv",".tsv",".txt",".yaml",".yml",".toml",""} and f.stat().st_size<=12_000_000:
                    receipts.append(dict(stage=sid,path=path,bytes=f.stat().st_size,sha256=sha(f),
                                         mtime_utc=datetime.fromtimestamp(f.stat().st_mtime,timezone.utc).isoformat()))
            matrix.append(rt)
    emit(M/"P106_historical_experiment_manifest.csv",receipts)
    emit(D/"historical_artifact_index.csv",assets)
    emit(R/"P106_historical_experiment_matrix.csv",matrix)

def truth(r,k):
    return r[k]=="True"

def funnel():
    from equivalent_view_validator import parse
    p=stage(104)
    path=p/"reports/P104_generation_all_requests.csv"
    tape=rows(path)
    assert len(tape)==len({r["sample_id"] for r in tape})==1800
    evidence=[path,p/"reports/P104_generation_by_seed.csv",p/"src/offline104.py",
              stage(97)/"src/match97.py",EXP/"P30_constrained_curriculum/src/sample30.py"]
    by=defaultdict(list)
    for r in tape:
        r["parsed"]=parse(r["raw"]) is not None
        r["closed"]=truth(r,"eos_prefix_legal") and bool(r["n_nodes"]) and int(r["n_nodes"])>0 and r["n_covered"]==r["n_nodes"]
        r["novel"]=(json.loads(r["ref"])["common"] is None and "common" not in json.loads(r["ref_unknown"])
                    if r["status"]=="UNIQUE_CIF" else None)
        for key in ("ALIGNN","P0"):
            r[f"observed_{key}"]=r[key]!=""
        for key in (r["case"],f"ALL_{r['arm']}","ALL_DESCRIPTIVE"):
            by[key].append(r)
    output,status,workload=[],[],[]
    for bucket,g in sorted(by.items()):
        assert len(g)==(1800 if bucket=="ALL_DESCRIPTIVE" else 900 if bucket.startswith("ALL_") else 300)
        def retain(name,pool,pred):
            kept=[r for r in pool if pred(r)]
            lost=[r for r in pool if not pred(r)]
            output.append(dict(scope=bucket,stage=name,total_requests=len(g),input_count=len(pool),pass_count=len(kept),
                               fail_count=len(lost),failure_rate=len(lost)/len(pool) if pool else None,
                               retained_per_request=len(kept)/len(g),
                               dropped_status=Counter(r["status"] for r in lost),joint_effect="流程计数；非反事实可挽回产出"))
            return kept
        w=retain("normal_EOS",g,lambda r:truth(r,"normal_readout") and r["first_eos"]!="")
        w=retain("parser",w,lambda r:r["parsed"])
        w=retain("native_graph",w,lambda r:truth(r,"graph_native"))
        w=retain("node_coverage_and_closure",w,lambda r:r["closed"])
        w=retain("P96_finite_single_geometry_pass",w,lambda r:r["status"]=="UNIQUE_CIF")
        assert len(w)==sum(r["status"]=="UNIQUE_CIF" for r in g)
        u=retain("E3_unique_per_arm_per_seed",w,lambda r:truth(r,"unique"))
        novel=retain("common_reference_novelty",u,lambda r:r["novel"])
        groups=defaultdict(list)
        for r in w:groups[r["case"],r["E3_rep"]].append(r)
        for field in ("ALIGNN","P0","BOTH"):
            def observed(r):
                return all(r[f"observed_{key}"] for key in ("ALIGNN","P0")) if field=="BOTH" else r[f"observed_{field}"]
            elig=retain(f"{field}_available_in_novel_E3_class",novel,
                        lambda r:any(observed(e) for e in groups[r["case"],r["E3_rep"]]))
            retain(f"{field}_joint_yield",elig,
                   lambda r:any(truth(e,f"{field}_hit") for e in groups[r["case"],r["E3_rep"]]))
        status.append(dict(scope=bucket,n=len(g),p96_status=Counter(r["status"] for r in g),
                           parser_all=sum(r["parsed"] for r in g),closure_all=sum(r["closed"] for r in g),
                           exact_raw_duplicate=len(g)-len({r["raw"] for r in g}),missing_cif=sum(not r["cif"] for r in g),
                           missing_any_proxy_in_reasonable=sum(not (r["observed_ALIGNN"] and r["observed_P0"]) for r in w)))
        if bucket.startswith("ALL_"):continue
        for f in sorted((p/"data/generation"/bucket).glob("block_*.json")):
            value=read(f)
            evidence.append(f)
            record=value["records"]
            timer=value.get("timing") or value.get("metrics") or value
            pos=[r["first_eos"]+1 if r["first_eos"] is not None else 415 for r in record]
            n=len(pos)
            assert n==20
            workload.append(dict(scope=bucket,block=f.stem,rows=n,model_last_eos_step=max(pos),
                                 theoretical_active_row_steps=sum(pos),theoretical_stop_at_last_eos_dense=n*max(pos),
                                 executed_row_steps=timer["calculated_row_tokens"],executed_steps=timer["physical_steps"],
                                 native_mask_cpu_s=timer["mask_cpu_s"],native_state_cpu_s=timer["update_cpu_s"],
                                 full_415_slots=415*n,last_eos_status=Counter(r["readout_status"] for r in record),
                                 wall=timer["wall_s"],held_segment_s=timer["held_segment_s"], timing_keys=list(timer)[:30]))
    emit(R/"P106_generation_funnel_analysis.csv",output)
    emit(D/"p104_endpoint_status.csv",status)
    assert len(workload)==90
    emit(D/"p104_saved_batch_workload.csv",workload)
    emit(D/"p104_request_funnel.csv",({k:r[k] for k in ("sample_id","request_id","case","first_eos","normal_readout",
              "parsed","graph_native","closed","status","unique","novel","ALIGNN","P0")} for r in tape))
    seal=p/"SHA256SUMS"
    hashes={line.split("  ",1)[1].removeprefix("./"):line.split("  ",1)[0]
            for line in seal.read_text().splitlines() if "  " in line}
    checked=[]
    for f in evidence:
        value=sha(f)
        expected=hashes.get(relpath(f.resolve(),p))
        assert expected is None or value==expected, f
        checked.append(dict(path=relpath(f,ROOT),sha256=value,size=f.stat().st_size,
                            expected_p104_sha=expected or "",check="MATCH" if expected else "NO_P104_ENTRY"))
    checked.append(dict(path=relpath(seal,ROOT),sha256=sha(seal),size=seal.stat().st_size,check="seal_source"))
    emit(M/"funnel_input_files.csv",checked)

if __name__=="__main__":
    import sys
    {"history":audit,"funnel":funnel}[sys.argv[1]]()

