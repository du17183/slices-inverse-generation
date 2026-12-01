"""Seed-paired graph and quality statistics and post-C feasibility witnesses."""
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
import recover as p21_recover

from competition_run import ARMS,set_keys
from certify import witness
from p22_data import OUT,arm_data,calibration,cohort,jdump,read,rows,save,sha,store


def aggregate(points):
    def average(k):
        v=[q[k] for q in points if q.get(k) is not None]
        return float(np.mean(v)) if v else None
    ok=sum(q["status"]=="OK" for q in points)
    return dict(n=len(points),valid=ok,complete=sum(q.get("relation")=="EQUIVALENT" for q in points),
        graph_unknown=sum(q.get("relation","UNKNOWN").startswith(("INCONCLUSIVE","UNAVAILABLE","UNKNOWN")) for q in points),
        geometry_severe=sum(bool(q.get("severe")) for q in points),
        system_hit=sum(q.get("crystal_system")==q["target_system"] for q in points),
        solver_converged=sum(q.get("converged") is True for q in points),
        known_solver_state=sum(q.get("converged") is not None for q in points),
        **{k:average(k) for k in ("recall","precision","F1","nonedge_admission","nonedge_false_count","collision_n",
                         "min_distance_A","fit_seconds","mlip_seconds","nit","evals","OAMS_MaxF_eV_A","OAML_energy_eV_atom",
                         "edge_band_satisfied","edge_violation_A")},
        lost_positive_any=sum(q.get("lost_target_edges_vs_N0",0)>0 for q in points))


def paired(endpoints,base,other,keys):
    d={}
    for cid in keys:
        a,b=endpoints.get((cid,base)),endpoints.get((cid,other))
        if not a or not b or a["status"]!="OK" or b["status"]!="OK":
            continue
        d[cid]=(a,b)
    clusters=defaultdict(list)
    for a,b in d.values():
        clusters[a["cluster"]].append(int(b["relation"]=="EQUIVALENT")-int(a["relation"]=="EQUIVALENT"))
    if not d:
        return dict(n=0)
    arr=np.array([(sum(x),len(x)) for x in clusters.values()])
    rng=np.random.default_rng(220221)
    boot=[]
    for _ in range(10):
        draw=arr[rng.integers(len(arr),size=(1000,len(arr)))].sum(axis=1)
        boot.extend(draw[:,0]/draw[:,1])
    new=[cid for cid,(a,b) in d.items() if b["relation"]=="EQUIVALENT" and a["relation"]!="EQUIVALENT"]
    losses=[cid for cid,(a,b) in d.items() if a["relation"]=="EQUIVALENT" and b["relation"]!="EQUIVALENT"]
    return dict(n=len(d),clusters=len(clusters),delta=float(arr[:,0].sum()/arr[:,1].sum()),
                boot95=np.quantile(boot,[.025,.975]).tolist(),new=new,lost=losses,
                nonedge_delta=float(np.mean([b["nonedge_admission"]-a["nonedge_admission"] for a,b in d.values()])),
                target_system_delta=float(np.mean([int(b.get("crystal_system")==b["target_system"])-
                  int(a.get("crystal_system")==a["target_system"]) for a,b in d.values()])),
                recall_delta=float(np.mean([b["recall"]-a["recall"] for a,b in d.values()
                                if a.get("recall") is not None and b.get("recall") is not None])))


def flatten(qs):
    return [{k:jdump(v) if isinstance(v,(list,tuple,dict)) else v for k,v in q.items()} for q in qs]


def run_after_c(endpoints):
    root=OUT/"post_C_feasibility_witnesses"
    root.mkdir()
    new=0
    prior=rows(OUT/"feasibility_status.csv")
    cal_rows=[r for r in prior if r["domain"]=="FIXED_S0" and r["status"] in ("UNKNOWN","BOUNDED_CONFLICT")]
    for row in cal_rows:
        cid=row["id"]
        usable=[endpoints[cid,a] for a in ARMS[2:] if (cid,a) in endpoints and
                endpoints[cid,a]["status"]=="OK" and endpoints[cid,a].get("relation")=="EQUIVALENT"]
        if not usable:
            continue
        s0,_,g,orders,_,bands,ratio=arm_data(cid)
        for q in usable:
            file=OUT/q["structure_path"]
            s=Structure.from_dict(read(file))
            proof=witness(s,s0,g,orders,bands,ratio,q["target_system"])
            if proof:
                if row["status"]=="BOUNDED_CONFLICT":
                    raise RuntimeError(f"C contradicts a certified conflict: {cid}")
                path=root/(cid+"_"+q["arm"]+".json")
                cif=root/(cid+"_"+q["arm"]+".cif")
                save(path,dict(**proof,source_slices=row["source_slices"],old_status=row["status"],arm=q["arm"]))
                s.to(filename=str(cif))
                row.update(status="FOUND",arm=q["arm"],witness=str(path.relative_to(OUT)),
                           cif=str(cif.relative_to(OUT)),cif_sha=sha(cif))
                new+=1
                break
    store(OUT/"feasibility_status_post_C.csv",prior)
    return new


def main():
    ids,focus,conflicts,controls=cohort()
    calibration()
    points=read(OUT/"pilot_C_results.json")
    if read(OUT/"C_gate.json")["pass"]:
        points+=read(OUT/"scale_C_results.json")
    with (OUT/"mlip_progress.jsonl").open() as f:
        quality={(q["id"],q["arm"]):q for q in map(json.loads,f)}
    endpoints={}
    for q in points:
        i,a=q["candidate_id"],q["arm"]
        phys=quality[i,a]
        q.update({k:phys.get(k) for k in ("physical_status","OAML_status","OAMS_MaxF_eV_A","OAML_energy_eV_atom")})
        q["mlip_seconds"]=phys.get("seconds")
        endpoints[i,a]=q
        q["nonedge_false_count"]=len(q.get("competing_false",[]))
    for (i,a),q in endpoints.items():
        ref=endpoints[i,"N1"]
        de,df=None,None
        if all(g.get("OAML_energy_eV_atom") is not None and g.get("OAMS_MaxF_eV_A") is not None for g in (q,ref)):
            de=q["OAML_energy_eV_atom"]-ref["OAML_energy_eV_atom"]
            df=q["OAMS_MaxF_eV_A"]-ref["OAMS_MaxF_eV_A"]
        q.update(delta_E_vs_N1=de,delta_MaxF_vs_N1=df,
            passes_new_recovery_quality=(de is not None and de<=.05 and df<=.25 and not q.get("severe",True)
                and q.get("collision_n",999)<=endpoints[i,"N0"].get("collision_n",-1) and q.get("collision_n")==0
                and q.get("crystal_system")==q["target_system"]))
    samples=dict(generated=[i for i in ids if i not in controls],focused=focus,
                 other_generated=[i for i in ids if i not in controls and i not in focus],
                 historical_conflict=conflicts,control=controls,
                 nonconflict=[i for i in ids if i not in conflicts and i not in controls])
    summary={}
    for k,members in samples.items():
        q={}
        for a in ARMS:
            q[a]=aggregate([endpoints[i,a] for i in members if (i,a) in endpoints])
        summary[k]=q
    delta={}
    for cohort_name,members in samples.items():
        delta[cohort_name]={f"{other}-{base}":paired(endpoints,base,other,members)
                for base,other in (("N2","N3"),("N3","N4"),("N4","N5"),("N2","N5"),("N0","N5"),("N1","N5"))}
    changes=[]
    for (cid,arm),q in endpoints.items():
        if arm not in ARMS[2:] or q["status"]!="OK" or endpoints[cid,"N2"]["status"]!="OK":
            continue
        tgt=set_keys(q["target_graph"])
        ref=set_keys(endpoints[cid,"N2"]["observed_graph"])
        after=set_keys(q["observed_graph"])
        lost=(ref-after)&tgt
        gain=(after-ref)&tgt
        changes.append(dict(candidate_id=cid,subset=q["subset"],arm=arm,
            n_target_lost=len(lost),n_target_gained=len(gain),lost=sorted(lost),gained=sorted(gain),
            partial_tradeoff=bool(lost and gain),new_false=len((after-ref)-tgt),removed_false=len((ref-after)-tgt)))
    strata=defaultdict(list)
    for cid in samples["generated"]:
        if (cid,"N5") in endpoints and endpoints[cid,"N5"]["status"]=="OK":
            a,b=endpoints[cid,"N2"],endpoints[cid,"N5"]
            s,_,g,_,_,_,_=arm_data(cid)
            e0,e1=set_keys(a["observed_graph"]),set_keys(b["observed_graph"])
            goal=set_keys(b["target_graph"])
            element_classes=defaultdict(set)
            for e in goal: 
                element_classes["/".join(sorted((g.symbols[e[0]],g.symbols[e[1]])))].add(e)
            for pair,es in element_classes.items():
                strata["element_pair",pair].append((cid,len(es),len(es&e0),len(es&e1)))
            strata["target_system",b["target_system"]].append((cid,len(goal),len(goal&e0),len(goal&e1)))
    strata_rows=[]
    for (kind,label),v in strata.items():
        n,d,e=np.sum([(r[1],r[2],r[3]) for r in v],axis=0)
        strata_rows.append(dict(scope=kind,label=label,structures=len(v),target_edges=int(n),
                                recall_N2=d/n,recall_N5=e/n,exploratory=True))
    graph_names=("candidate_id","subset","cluster","arm","target_system","status","relation","precision","recall","F1",
                 "n_matched","n_source","n_pred","certificate","periodic_rank","periodic_index","components","nonedge_universe",
                 "nonedge_admission","nonedge_false_count","lost_target_edges_vs_N0")
    quality_names=("candidate_id","subset","arm","status","severe","min_distance_A","crystal_system","target_system","sg",
                    "volume_A3","volume_change","collision_n","converged","nit","fit_seconds","physical_status","OAML_status",
                    "OAMS_MaxF_eV_A","OAML_energy_eV_atom","delta_E_vs_N1","delta_MaxF_vs_N1","passes_new_recovery_quality")
    store(OUT/"neighbor_competition_ablation.csv",flatten(points))
    store(OUT/"graph_recovery_metrics.csv",flatten([{k:q.get(k) for k in graph_names} for q in points]))
    store(OUT/"geometry_quality_metrics.csv",flatten([{k:q.get(k) for k in quality_names} for q in points]))
    store(OUT/"edge_recovery_tradeoffs.csv",flatten(changes or [{"status":"NO_CASE"}]))
    store(OUT/"exploratory_strata.csv",strata_rows or [{"status":"NO_CASE"}])
    new=run_after_c(endpoints)
    gains=delta["generated"]["N5-N2"].get("new",[])
    total_fit=float(sum(q.get("fit_seconds") or 0 for q in points if q["subset"]=="generated" and q["arm"]=="N5"))
    tab=dict(status=Counter(q["status"] for q in points),cohorts=summary,deltas=delta,
             N5_gains=[{"id":cid,"quality_pass":endpoints[cid,"N5"]["passes_new_recovery_quality"]} for cid in gains],
             summed_N5_fit_s=total_fit,N5_s_per_gained=total_fit/len(gains) if gains else None,
             N5_with_paired_tradeoff=sum(q["partial_tradeoff"] and q["arm"]=="N5" and q["subset"]=="generated" for q in changes),
             after_C_more_found=new)
    save(OUT/"C_summary.json",tab)
    print(jdump({k:tab[k] for k in ("status","after_C_more_found","N5_gains","N5_with_paired_tradeoff")}),flush=True)


if __name__=="__main__":
    main()
