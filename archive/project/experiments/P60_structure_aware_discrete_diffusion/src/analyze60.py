"""Structure-level novelty and cluster-paired budgets for P60."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import warnings

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from common60 import EXP, HERE, ROOT, dump, load, seed, sha
from data60 import BOS, read_events, read_csv
from geometry38 import metric, profile

CFG=load("configs/generation.json")
ARMS=("B0","B1","B2","B3","B4","B5","B6","C0")


def eval_match(s,t,m):
    return m.fit(s,t) and m.fit(t,s)


def cif_refs(formulas):
    """Recover the complete reference index and parse candidates only within formula."""
    a=ROOT/"data/metadata/structure_groups.csv"
    b=EXP/"P26_dataset_reconstruction/reports/P26_dataset_B_manifest.csv"
    raw=ROOT/"data/raw/cifs_filtered.json"
    external=ROOT/"repositories/SLICES/data/mp20/train.csv"
    a_table=read_csv(a)
    ext_ids={x["Group_ID"] for x in read_csv(EXP/"P27_pretrain_transfer/data_manifest/B_external_train.csv")}
    assert len(ext_ids)==21680
    in_b={x["Group_ID"]:x for x in read_csv(b)}
    a_data=json.loads(raw.read_text())
    esrc=read_csv(external)
    matched_source=[]
    by_formula=defaultdict(list)
    lost=defaultdict(list)
    train=list(filter(lambda row:row["split"]=="train",a_table))
    assert len(train)==1903
    stage=EXP/"P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv"
    a_info={x["Group_ID"]:x for x in read_csv(stage)}
    for r in train:
        source=a_data[int(r["source_cif_index"])]["cif"]
        gid=r["group_id"]
        expected=a_info[gid]
        assert hashlib.sha256(source.encode()).hexdigest()==expected["CIF_SHA256"],gid
        formula=Composition(expected["Composition"]).reduced_formula
        if formula in formulas:
            by_formula[formula].append((gid,source))
    for gid in sorted(ext_ids):
        r=in_b[gid]
        assert r["Source_CIF_Path"]=="repositories/SLICES/data/mp20/train.csv" and r["Split"]=="train"
        source=esrc[int(r["Source_Row_0Based"])]["cif"]
        assert r["Source_CIF_SHA256"]==hashlib.sha256(source.encode()).hexdigest(),gid
        formula=Composition(r["Composition"]).reduced_formula
        if formula in formulas:
            by_formula[formula].append((gid,source))
    refs=defaultdict(list)
    for f,examples in by_formula.items():
        for gid,text in examples:
            try:
                st=Structure.from_str(text,fmt="cif")
                assert st.composition.reduced_formula==f
                refs[f].append((gid,st))
            except Exception as exc:
                lost[f].append((gid,repr(exc)))
    dump("metrics/novelty_reference.json",dict(index_size=len(train)+len(ext_ids),legacy_A_train=len(train),external_train=len(ext_ids),
          parsed_for_compatible_formula=sum(map(len,refs.values())),failed=dict(lost),matched_possible_formulas=len(by_formula),
          excluded_by_composition=len(train)+len(ext_ids)-sum(map(len,by_formula.values())),
          source_sha256={str(x.relative_to(ROOT)):sha(x) for x in (a,b,raw,external,stage)}))
    return refs,lost


def comparison_group(task):
    m=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    selected,references,unresolved=task
    reps=[]
    result=[]
    warnings.filterwarnings("ignore",module="pymatgen")
    for row in selected:
        st=Structure.from_dict(load(Path(row["evidence_dir"])/row["structure_json"]))
        match_start=time.process_time()
        try:
            group=next((sid for sid,s in reps if eval_match(st,s,m)),None)
            if group is None:
                group=row["sample_id"]
                reps.append((group,st))
            hit=next((gid for gid,s in references if eval_match(st,s,m)),None)
            novelty=False if hit is not None else (None if unresolved else True)
            error=None
        except Exception as exc:
            group=None
            novelty=None
            hit=None
            error=repr(exc)
        seconds=time.process_time()-match_start
        fp=None
        try:
            fp=[p.tolist() if isinstance(p,np.ndarray) else float(p) for p in profile(st)]
        except Exception as exc:
            error=str(exc) if error is None else error+"; "+str(exc)
        result.append(dict(sample_id=row["sample_id"],formula=row["composition"],structure_class=group,
                           novel=novelty,training_match_group=hit,match_cpu_s=seconds,error=error,fp=fp))
    return result


def load_arms():
    frm=defaultdict(list)
    for p in sorted((HERE/"reconstruction/main").glob("*.json")):
        for r in load(p):
            frm[r["arm"]].append(r)
    expected=load("manifests/requests_main.json")
    for arm in ARMS:
        frm[arm].sort(key=lambda r:r["candidate_id"])
        assert [x["request_id"] for x in frm[arm]]==[x["request_id"] for x in expected],arm
    return frm


def topology_pair(task):
    from voltage_graph import Graph,equivalent
    old,new=task
    def graph(row):
        e=read_events([BOS,*row["token_ids"][:row["first_eos"]+1]])
        return Graph.from_edges([r[5][1] for r in e if r[1]=="NODE"],
                       [(r[5][0],r[5][1],r[5][3]) for r in e if r[1]=="EDGE"])
    try:
        a,b=graph(old),graph(new)
        out=equivalent(a,b,candidate_cap=2048,map_cap=192)
        return dict(sample_id=new["sample_id"],topology=out.verdict,maps=out.node_maps,checks=out.candidates,
                    same_normalized_bond_list=(a==b),changed_string=old["slices"]!=new["slices"])
    except Exception as e:
        return dict(sample_id=new["sample_id"],topology="UNVERIFIED",error=repr(e))


def unique(rows,links):
    seen=set()
    for row in rows:
        q=links.get(row["sample_id"],{})
        g=q.get("structure_class")
        if g is not None and g not in seen:
            seen.add(g)
            yield row


def proxy(row):
    p=row.get("eform_proxy")
    return abs(p-CFG["property_target"]) if row["reasonable"] and p is not None and math.isfinite(p) else None


def mean_or_none(data):
    return float(np.mean(data)) if len(data) else None


def characterize(rows,links):
    n=len(rows)
    valid=[r for r in rows if r["reasonable"]]
    found=list(unique(valid,links))
    novel=sum(links[r["sample_id"]]["novel"] is True for r in found)
    unknown=sum(links[r["sample_id"]]["novel"] is None for r in found)
    available=[p for r in valid if (p:=proxy(r)) is not None]
    seen_ids=[r["sample_id"] for r in valid]
    return dict(n=n,readout=sum(x["readout_status"]=="OK" for x in rows),
        c2_legal=sum(x["readout_status"]=="OK" and x["eos_prefix_legal"] for x in rows),
        syntax=sum(bool(x["syntax_valid"]) for x in rows),native_graph=sum(bool(x["native_graph_ok"]) for x in rows),
        endpoint=sum(bool(x["full_reconstruction"]) for x in rows),reasonable=len(valid),unique=len(found),
        novel_unique=novel,novel_unknown=unknown,structure_class_unknown=sum(links[x]["structure_class"] is None for x in seen_ids),
        proxy_n=len(available),proxy_mae=mean_or_none(available),proxy_hits=sum(p<=CFG["property_hit_half_width"] for p in available),
        fixed_token_positions=sum(bool(r.get("fixed_token_ok")) for r in rows),
        attempted_edits=sum(r.get("fixed_token_ok") is not None for r in rows),
        string_changed=sum(bool(r.get("edit_changed")) for r in rows),
        average_tokens=mean_or_none([r["first_eos"] for r in rows if r["first_eos"] is not None]),
        reconstruction_cpu_s=sum(r["worker_cpu_s"] for r in rows),
        match_cpu_s=sum(links[x]["match_cpu_s"] for x in seen_ids),
        failure_codes=dict(Counter(r["status"] for r in rows if not r["reasonable"])))


def timers(arms,links):
    clocks=defaultdict(list)
    for p in sorted((HERE/"generation/main").glob("block_*.json")):
        item=load(p)
        for k,(records,t) in item.items():
            ids={r["sample_id"] for r in records}
            rows=[r for r in arms[k] if r["sample_id"] in ids]
            service=sum(r["worker_cpu_s"] for r in rows)+sum(links[r["sample_id"]]["match_cpu_s"]
                   for r in rows if r["sample_id"] in links)
            ctrl=t.get("selector_wall_s",records[0].get("mask_cpu_s_per_block",0))
            clocks[k].append(dict(block=records[0]["block"],request_count=len(rows),cpu=service+ctrl,
                                 reconstruction_worker_process=service,selector_or_mask=ctrl,**t))
    return clocks


def prefix(arm,cost,cap):
    used=[0.,0.]
    accepted=[]
    for batch in cost:
        now=(batch["device_span_s"],batch["cpu"])
        if any(u+p>mx+1e-9 for u,p,mx in zip(used,now,cap)):
            break
        used=[u+p for u,p in zip(used,now)]
        accepted.append(batch["block"])
    visible=[r for r in arm if r["block"] in accepted]
    return visible,dict(blocks=accepted,gpu_s=used[0],cpu_s=used[1],n=len(visible))


def common_budgets(clocks):
    keys=("B1","B3","B4","B5","B6")
    def cost_bound(metric):
        return max(max(clocks[k][0][metric] for k in keys),min(sum(x[metric] for x in clocks[k]) for k in keys))
    return cost_bound("device_span_s"),cost_bound("cpu")


def repertoire(rows,links,assign):
    reps=defaultdict(set)
    for r in rows:
        v=links.get(r["sample_id"],{})
        if v.get("novel") is True and v["structure_class"] is not None:
            reps[assign[r["request_id"]]].add(v["structure_class"])
    return reps


def boot_novel(left,right,links,assign,label):
    a,b=repertoire(left,links,assign),repertoire(right,links,assign)
    ordered=sorted(set(assign.values()))
    rng=np.random.default_rng(seed("statistics",label))
    reps=np.empty(CFG["bootstrap"])
    for i in range(len(reps)):
        indices=set(rng.choice(ordered,size=len(ordered),replace=True))
        la=set().union(*(a[k] for k in indices if k in a))
        lb=set().union(*(b[k] for k in indices if k in b))
        reps[i]=len(la)-len(lb)
    la=len(set().union(*a.values()))
    lb=len(set().union(*b.values()))
    raw=np.quantile(reps,[.025,.975])
    centered=raw+(la-lb)-np.mean(reps)
    return dict(left=la,right=lb,delta=la-lb,change_relative=None if lb==0 else (la-lb)/lb,
                bootstrap_ci=raw.tolist(),centered_sensitivity_interval=centered.tolist(),
                bootstrap_mean=float(np.mean(reps)),groups=len(ordered),resamples=len(reps))


def geometry(pools,links):
    keep={}
    for arm,rows in pools.items():
        tokens=[links[r["sample_id"]]["fp"] for r in unique(rows,links) if links[r["sample_id"]]["fp"] is not None]
        keep[arm]=tokens
    common=min(map(len,keep.values()))
    if common<2:
        return dict(n=common,by_arm=None)
    estimates={}
    for arm,tokens in keep.items():
        d,a=metric(tokens)
        rng=np.random.default_rng(seed("equal-sample diversity",arm))
        values=[]
        for i in range(200):
            ix=rng.choice(len(tokens),size=common,replace=False)
            first=d[np.ix_(ix,ix)]
            second=a[np.ix_(ix,ix)]
            u=np.triu_indices(common,1)
            nearest=first.copy()
            np.fill_diagonal(nearest,np.inf)
            c=fcluster(linkage(squareform((first+first.T)/2,checks=False),method="complete"),
                       t=.20,criterion="distance")
            av=second[u];av=av[np.isfinite(av)]
            values.append([first[u].mean(),np.min(nearest,axis=1).mean(),len(set(c)),np.mean(av) if len(av) else np.nan])
        z=np.asarray(values)
        labels=("mean_pairwise","mean_nearest","clusters_0p2","mean_angle")
        estimates[arm]={k:dict(mean=float(np.mean(vals)),subsampling_interval=np.quantile(vals,[.025,.975]).tolist(),
                              draws=len(vals)) if len(vals) else None
                        for j,k in enumerate(labels) for vals in [z[np.isfinite(z[:,j]),j]]}
    return dict(n=common,repeats=200,by_arm=estimates)


def property_common(a,b,assign):
    x={r["request_id"]:proxy(r) for r in a}
    y={r["request_id"]:proxy(r) for r in b}
    k=sorted(i for i in x.keys()&y.keys() if x[i] is not None and y[i] is not None)
    if not k:
        return dict(n=0,delta=None)
    d=[x[i]-y[i] for i in k]
    by=defaultdict(list)
    for i,v in zip(k,d):
        by[assign[i]].append(v)
    vals=list(by.values())
    rng=np.random.default_rng(seed("property common"))
    draws=[]
    for i in range(CFG["bootstrap"]):
        chosen=rng.integers(len(vals),size=len(vals))
        draws.append(float(np.mean([v for j in chosen for v in vals[j]])))
    return dict(n=len(k),delta=float(np.mean(d)),bootstrap_ci=np.quantile(draws,[.025,.975]).tolist())


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    begun=time.monotonic()
    sys.path.insert(0,str(ROOT.parent/"experiments/20261121_compute-1_mattergpt_p10/src"))
    warnings.filterwarnings("ignore",category=UserWarning)
    arms=load_arms()
    flat=[r for a in arms.values() for r in a if r["reasonable"]]
    buckets=defaultdict(list)
    for r in flat:
        buckets[r["composition"]].append(r)
    refs,unknown=cif_refs(set(buckets))
    jobs=[(sorted(rows,key=lambda r:r["sample_id"]),refs[formula],bool(unknown[formula]))
          for formula,rows in sorted(buckets.items())]
    with ProcessPoolExecutor(max_workers=CFG["cpu_workers"]) as pool:
        linked=[d for batch in pool.map(comparison_group,jobs,chunksize=1) for d in batch]
        link={v["sample_id"]:v for v in linked}
        assert len(link)==len(flat)
        # Structural classes and novelty need a single identity throughout
        # candidate/deployment/bootstrap counts. If any member of a
        # tolerance class matches training, the class is already seen.
        member_labels=defaultdict(list)
        for row in linked:
            if row["structure_class"] is not None:
                member_labels[row["structure_class"]].append(row["novel"])
        class_novel={k:False if False in v else (None if None in v else True) for k,v in member_labels.items()}
        for row in linked:
            row["reference_match_novelty_per_structure"]=row["novel"]
            row["novel"]=class_novel.get(row["structure_class"])
        topo_work=[(arms["B0"][r["candidate_id"]],r) for arm in ("B3","B4","B5","B6") for r in arms[arm] if r["reasonable"]]
        edge=list(pool.map(topology_pair,topo_work,chunksize=8))
    dump("metrics/structure_identity.json",linked)
    dump("metrics/topology_identity.json",edge)
    arms_measure={k:characterize(a,link) for k,a in arms.items()}
    clocks=timers(arms,link)
    dump("metrics/arm_costs.json",clocks)
    req=load("manifests/requests_main.json")
    assignments={r["request_id"]:r["crystal_group"] for r in req}
    caps=common_budgets(clocks)
    deploy={}
    dual={}
    for mode,cap in (("device_only",(caps[0],math.inf)),("cpu_only",(math.inf,caps[1])),("dual",caps)):
        panel={}
        raw={}
        for k in ("B1","B3","B4","B5","B6"):
            samples,rec=prefix(arms[k],clocks[k],cap)
            combined=arms["B0"]+samples
            raw[k]=combined
            panel[k]=dict(**rec,common_B0_pool=500,measure=characterize(combined,link),
                          extra_endpoint_only=characterize(samples,link))
        panel["B5_v_B1"]=boot_novel(raw["B5"],raw["B1"],link,assignments,mode)
        assert panel["B5_v_B1"]["left"]==panel["B5"]["measure"]["novel_unique"]
        assert panel["B5_v_B1"]["right"]==panel["B1"]["measure"]["novel_unique"]
        deploy[mode]=panel
        if mode=="dual":
            dual=raw
    base=clocks["B1"][0]["device_span_s"]
    scaling={}
    for multiplier in (1,2,4,8,16,25):
        cap=base*multiplier
        scaling[str(multiplier)]={
          k:dict(cap_s=cap,**prefix(arms[k],clocks[k],(cap,math.inf))[1],
                 novel=characterize(arms["B0"]+prefix(arms[k],clocks[k],(cap,math.inf))[0],link)["novel_unique"])
          for k in ("B1","B5")}
    comparisons={}
    for k in ("B1","B2","B4","B6"):
        comparisons[f"B5_vs_{k}"]=boot_novel(arms["B5"],arms[k],link,assignments,k)
    comparisons["B4_vs_B3"]=boot_novel(arms["B4"],arms["B3"],link,assignments,"B4-B3")
    k_visible={r["request_id"] for r in arms["B5"] if len(r.get("policy_mask_events",[]))>=2}
    comparisons["B5_vs_B6_k_ge_2"]=boot_novel([r for r in arms["B5"] if r["request_id"] in k_visible],
                    [r for r in arms["B6"] if r["request_id"] in k_visible],link,assignments,"k>=2")
    by_arm_topology=defaultdict(Counter)
    for response in edge:
        k=response["sample_id"].split(":")[1]
        l=link[response["sample_id"]]
        by_arm_topology[k][f"{response['topology']}_novel{l['novel']}"]+=1
    cost_guards={
        k:dict(cpu_s=sum(v["cpu"] for v in xs),gpu_span_s=sum(v["device_span_s"] for v in xs),
               task_wall_s=sum(v["wall_s"] for v in xs),physical_forwards=sum(v["forward"] for v in xs))
        for k,xs in clocks.items()}
    geo_equal=geometry({k:arms[k] for k in ARMS},link)
    geo_dual=geometry({"B0":arms["B0"],"C0":arms["C0"],**dual},link)
    property_pair={k:property_common(arms["B5"],arms[k],assignments) for k in ("B0","B1","B2","B4","B6")}
    prop_ref=EXP/"P28_fudge_mbr/data/proxy_P0_receipt.json"
    for path,digest in load(prop_ref)["sources"].items():
        assert sha(ROOT/path)==digest,path
    dump("metrics/analysis.json",dict(arms=arms_measure,topology=dict(by_arm_topology),maximum_common_budget=dict(device_s=caps[0],cpu_s=caps[1]),
         comparisons=comparisons,costs=cost_guards,deploy=deploy,scale=scaling,
         geometry_equal=geo_equal,geometry_budget=geo_dual,property_common=property_pair,
         dependent_edit_multi_edges=len(k_visible),cpu_analysis_wall_s=time.monotonic()-begun))
    print("complete",arms_measure,flush=True)


if __name__=="__main__":
    main()
