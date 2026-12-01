"""Paired prespecified tests, failure ledger and compact distribution summaries."""
from collections import Counter, defaultdict
import csv
from itertools import chain

import numpy as np

from p21_common import OUT,jdump,read,rows,save,store


def aggregate(rows_, endpoints=("min_distance_A","mean_violation_A","max_violation_A","edge_satisfied",
                       "precision","recall","F1","native_loss","collision_count","fit_seconds")):
    out={k:float(np.mean(t)) for k in endpoints if (t:=[r[k] for r in rows_ if r.get(k) is not None])}
    out.update(n=len(rows_),confirmed=sum(r["relation"]=="EQUIVALENT" for r in rows_),
               equiv_unknown=sum(r["relation"].startswith(("INCONCLUSIVE","UNAVAILABLE")) for r in rows_),
               collision_n=sum(r["collision_count"]>0 for r in rows_),
               converged=sum(r.get("converged") is True for r in rows_),
               convergence_known=sum(r.get("converged") is not None for r in rows_),
               max_principal_strain_gt10=sum(r["max_principal_strain"]>.10 for r in rows_),
               volume_gt15=sum(abs(r["relative_volume_change"])>.15 for r in rows_),
               systems=Counter(r["crystal_system"] for r in rows_))
    return out


def clustered(r3, control, keys):
    d=defaultdict(list)
    for k in keys:
        x,y=r3[k],control[k]
        d[x["cluster"]].append(int(x["relation"]=="EQUIVALENT")-int(y["relation"]=="EQUIVALENT"))
    a=np.array([(sum(v),len(v)) for v in d.values()])
    rng=np.random.default_rng(210312)
    draws=[]
    for _ in range(10):
        s=a[rng.integers(len(a),size=(1000,len(a)))].sum(axis=1)
        draws.extend(s[:,0]/s[:,1])
    return dict(paired_n=len(keys),cluster_n=len(d),delta=float(a[:,0].sum()/a[:,1].sum()),
        ci=np.quantile(draws,[.025,.975]).tolist(),
        gain=sum(sum(t==1 for t in v) for v in d.values()),loss=sum(sum(t==-1 for t in v) for v in d.values()))


def dump_flat(path,recs):
    store(path,[{k:jdump(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()} for row in recs])


def combined_csv(target,phase_names,suffix):
    files=[OUT/(p+"_"+suffix+".csv") for p in phase_names]
    files=[p for p in files if p.exists()]
    fields={}
    for path in files:
        with path.open() as f:
            fields.update(dict.fromkeys(next(csv.reader(f))))
    with (OUT/(target+".csv")).open("x",newline="") as f:
        out=csv.DictWriter(f,list(fields))
        out.writeheader()
        for path in files:
            with path.open() as src:
                out.writerows(csv.DictReader(src))


def physical_pass(q,base):
    a=q.get("OAMS_MaxF_eV_A")
    b=base.get("OAMS_MaxF_eV_A")
    c=q.get("OAML_energy_eV_atom")
    d=base.get("OAML_energy_eV_atom")
    if any(x is None for x in (a,b,c,d)):
        return None,None,None
    df=a-b
    de=c-d
    return bool(df<=.25 and de<=.05),df,de


def distributions():
    phase=["pilot","expansion","variable_matched"]
    combined_csv("edge_distance_distribution",phase,"edge_distance_distribution")
    combined_csv("graph_recovery",phase,"graph_recovery")
    d=defaultdict(list)
    scale=Counter()
    native_conflicts=set()
    native={(q["candidate_id"],q["native_edge_index"]):float(q["native_target_A"])
            for q in rows(OUT/"gfnff_edge_target_audit.csv") if q["stage"]=="S0" and q["native_target_A"]}
    with (OUT/"edge_distance_distribution.csv").open() as f:
        for q in csv.DictReader(f):
            d[q["subset"],q["arm"],q["type"]].append(float(q["distance_A"]))
            if q["arm"]=="R0" and q["type"]=="SOURCE_EDGE":
                scale[q["support"]]+=1
                cid=q["candidate_id"]
                x=native.get((cid,q["edge_index"]))
                if x is not None and (x<float(q["low_A"])-.02 or x>float(q["high_A"])+.02):
                    native_conflicts.add((cid,q["edge_index"]))
    pack=[]
    for (subset,arm,kind),v in d.items():
        p=np.quantile(v,[.05,.25,.5,.75,.95]).tolist()
        pack.append(dict(subset=subset,arm=arm,kind=kind,n=len(v),mean=np.mean(v),
                         p05=p[0],p25=p[1],median=p[2],p75=p[3],p95=p[4]))
    store(OUT/"distance_quantiles.csv",pack)
    return scale,native_conflicts


def main():
    old_runs=["pilot","expansion","variable_matched"]
    records=list(chain.from_iterable(read(OUT/(p+"_results.json")) for p in old_runs))
    mlips=read(OUT/"mlip_results.json")
    # Original variable exploratory arms have a distinct path and stay out of the paired symmetry test.
    mlips=[q for q in mlips if q["arm"]!="R3V"]+read(OUT/"mlip_matched_results.json")
    physical={(q["candidate_id"],q["arm"]):q for q in mlips}
    all_=[q for q in records if q["status"]=="OK"]
    tab=defaultdict(dict)
    for q in all_:
        p=physical.get((q["candidate_id"],q["arm"]),{})
        q.update({k:p.get(k) for k in ("physical_status","OAML_status","OAMS_MaxF_eV_A","OAML_energy_eV_atom","mlip_seconds")})
        tab[q["arm"]][q["candidate_id"]]=q
    assert len(tab["R0"])==106
    keys=[k for k,v in tab["R0"].items() if v["subset"]=="generated"]
    paired={arm:clustered(tab["R3"],tab[arm],keys) for arm in ("R0","R1","RN")}
    group=defaultdict(list)
    for q in all_:
        group[q["subset"],q["arm"]].append(q)
    summaries={f"{sub}|{arm}":aggregate(v) for (sub,arm),v in group.items()}
    gains=[]
    alternatives=[]
    failure=[]
    differences=[]
    supports,target_conflicts=distributions()
    for cid,r3 in tab["R3"].items():
        r0,r1,rn,r2=(tab[a][cid] for a in ("R0","R1","RN","R2"))
        trial_guard=physical_pass(r3,r1)
        upheld=trial_guard[0] is True and r3["collision_count"]==0
        if r3["subset"]=="generated" and r3["relation"]=="EQUIVALENT" and (
            r0["relation"]!="EQUIVALENT" or r1["relation"]!="EQUIVALENT" or rn["relation"]!="EQUIVALENT"):
            gains.append(dict(candidate_id=cid,passes_quality=upheld))
        for q in (rn,r2,r3,tab["R3F"].get(cid),tab["R3V"].get(cid)):
            if q is None:
                continue
            tag=q["arm"]
            point,df,de=physical_pass(q,r1)
            native_conf=sum(c==cid for c,_ in target_conflicts)
            fit_limit=not q["converged"] and "LIMIT" in q.get("opt_message","").upper()
            flags=[]
            if q["relation"].startswith("INCONCLUSIVE"): flags.append("EQUIVALENCE_SEARCH_UNRESOLVED")
            if native_conf: flags.append("NATIVE_TARGET_OUTSIDE_CALIBRATION_DESCRIPTIVE")
            if q["interval_conflicts"] and tag!="R3V": flags.append("FIXED_CELL_EMPIRICAL_CONSTRAINT_CONFLICT")
            if q["collision_count"]: flags.append("COLLISION_GUARD_FAIL")
            if fit_limit: flags.append("OPTIMIZER_BUDGET_EXHAUSTED")
            if not q["converged"] and not fit_limit: flags.append("OTHER_OPTIMIZER_NONCONVERGENCE")
            if q["converged"] and q["relation"].startswith("DIFFERENT"): flags.append("CONVERGED_WITH_GRAPH_MISMATCH")
            if q["relation"].startswith("DIFFERENT") and q["edge_satisfied"]>=.95: flags.append("DISTANCE_PASS_BUT_GRAPH_MISMATCH")
            if point is None: flags.append("MLIP_GUARD_UNEVALUABLE")
            if point is False: flags.append("MLIP_DELTA_GUARD_FAIL")
            if tag in ("R3F","R3V") and q["crystal_system"]!=r0["target_system"]: flags.append("TARGET_SYSTEM_CHANGED")
            if tag=="R3V" and (q["max_principal_strain"]>.1 or abs(q["relative_volume_change"])>.15):
                flags.append("CELL_DEFORMATION_GUARD_FAIL")
            failure.append(dict(candidate_id=cid,subset=q["subset"],arm=tag,converged=q["converged"],
                 graph_relation=q["relation"],flags=flags or ["NO_FLAG"],proven_integer_label_error=False,
                 proven_node_map_error=False,native_target_outside_calibration=native_conf,
                 fixed_conflict_evidence=q["interval_conflicts"] if tag!="R3V" else []))
            differences.append(dict(candidate_id=cid,subset=q["subset"],arm=tag,rel0=r0["relation"],rel1=r1["relation"],
                 rel_after=q["relation"],R0_interval_violation_A=r0["mean_violation_A"],after_interval_violation_A=q["mean_violation_A"],
                 R0_edge_loss=r0["edge_loss"],after_edge_loss=q["edge_loss"],R0_native_loss=r0["native_loss"],
                 after_native_loss=q["native_loss"],R0_collision_loss=r0["collision_loss"],after_collision_loss=q["collision_loss"],
                 E_before_eV_atom=r0["OAML_energy_eV_atom"],E_after_eV_atom=q["OAML_energy_eV_atom"],
                 E_diff_vs_R1_eV_atom=de,MaxF_diff_vs_R1_eV_A=df,mlip_guard=point,no_collision=q["collision_count"]==0,
                 system_after=q["crystal_system"],initial_sg=r0["sg"],sg_after=q["sg"],delta_V=q["relative_volume_change"],
                 max_principal_strain=q["max_principal_strain"],relative_gram_delta=q["relative_gram_delta"]))
            if tag=="R3V":
                alternatives.append(dict(candidate_id=cid,R3F=tab["R3F"][cid]["relation"],R3V=q["relation"],R3=r3["relation"],
                    system_OK=q["crystal_system"]==r0["target_system"],strain=q["max_principal_strain"],
                    volume=q["relative_volume_change"],dF=df,dE=de,physics=point,collision=q["collision_count"]))
    dump_flat(OUT/"realizability_metrics.csv",all_+rows(OUT/"technical_unevaluable.csv"))
    dump_flat(OUT/"geometry_recovery_ablation.csv",records+rows(OUT/"technical_unevaluable.csv"))
    dump_flat(OUT/"per_sample_recovery.csv",differences)
    dump_flat(OUT/"failure_taxonomy.csv",failure+[
        dict(candidate_id=r["candidate_id"],subset=r["subset"],arm="NONE",flags=["TECHNICAL_UNEVALUABLE_S0"])
        for r in rows(OUT/"technical_unevaluable.csv")])
    flag_counts=Counter(flag for r in failure if r["arm"]=="R3" and r["subset"]=="generated" for flag in r["flags"])
    result=dict(arms=summaries,paired=paired,generated_new_R3=gains,variable=alternatives,
        distance_supports=supports,native_calibration_mismatch=len(target_conflicts),
        generated_R3_flags=flag_counts,mlip_status=Counter((r.get("physical_status") or "UNKNOWN") for r in all_))
    save(OUT/"BC_summary.json",result)
    print(jdump(result))


if __name__=="__main__":
    main()
