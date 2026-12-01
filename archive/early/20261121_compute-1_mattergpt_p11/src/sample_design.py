"""Prepare auditable probability sampling panels, without property evaluation."""
from collections import Counter,defaultdict
from math import sqrt

import numpy as np
from scipy.stats import rankdata

from common import OUT,load_csv,write_csv,write_json,yes,digest

SEED=2026112109
SIZES=(20,40,60,100)
DESIGNS=("A_RANDOM","B_TARGET_DISTANCE","C_DISAGREEMENT_DRAFT")
COST={"light":(16,1,6),"transition":(24,4,16),"heavy_or_f_block":(32,8,36)}


def frame(master):
    order=sorted((r for r in master if r["cohort"]=="historical_legacy_1000" and r["CIF_ID"]),key=lambda r:int(r["raw_order"]))
    first={}
    groups=defaultdict(list)
    for r in order:
        first.setdefault(r["Independent_Structure_ID"],r)
    for r in first.values():
        f,g=r["terminal_formation_energy_ml_eV_atom"],r["terminal_bandgap_alignn_eV"]
        if not (f and g):
            continue
        target=f"({r['target_eform']},{r['target_gap']})"
        distance=(abs(float(f)-float(r["target_eform"]))+abs(float(g)-float(r["target_gap"])))/.7
        dis=None
        if r["p9_bandgap_prediction"] and r["p9_formation_prediction"]:
            dis=(abs(float(r["p9_bandgap_prediction"])-float(g))+abs(float(r["p9_formation_prediction"])-float(f)))/.7
        scope="heavy_or_f_block" if yes(r["high_Z"]) or yes(r["f_block"]) else "transition" if yes(r["transition_metal"]) else "light"
        groups[target].append({**r,"target":target,"distance":distance,"proxy_disagreement":dis,"complexity":scope})
    for group in groups.values():
        distance=np.array([r["distance"] for r in group])
        split=np.median(distance)
        thirds=np.quantile(distance,[1/3,2/3])
        risk=np.array([r["proxy_disagreement"] if r["proxy_disagreement"] is not None else np.nan for r in group])
        missing=np.isnan(risk)
        rr=rankdata(np.where(missing,np.nanmedian(risk) if not missing.all() else 0,risk))/len(group)
        novel=np.array([0. if r["novelty_category_on_structure"] in ("A","B") else
                         .5 if r["novelty_category_on_structure"]=="C" else 1. for r in group])
        mix=.5*rankdata(distance)/len(group)+.3*rr+.2*novel
        cut=np.median(mix)
        for i,r in enumerate(group):
            r.update(distance_tercile="low" if distance[i]<=thirds[0] else "medium" if distance[i]<=thirds[1] else "high",
                     disagreement_top=bool(not missing[i] and rr[i]>=2/3),A_RANDOM="TARGET",
                     B_TARGET_DISTANCE="NEARER" if distance[i]<=split else "FARTHER",
                     C_DISAGREEMENT_DRAFT="LOWER_COMPOSITE" if mix[i]<=cut else "UPPER_COMPOSITE")
    return [r for group in groups.values() for r in group],len(first)


def allocation(strata,n):
    quotas={s:min(2,len(r)) for s,r in strata.items()}
    total=sum(map(len,strata.values()))
    assert sum(quotas.values())<=n<=total
    for _ in range(n-sum(quotas.values())):
        candidates=[s for s in quotas if quotas[s]<len(strata[s])]
        key=max(candidates,key=lambda s:(len(strata[s])*n/total-quotas[s],s))
        quotas[key]+=1
    return quotas


def task_manifest(r,scope,pi):
    return {"scope":scope,"request_id":r["request_id"],"structure_id":r["Independent_Structure_ID"],
            "CIF_ID":r["CIF_ID"],"cif":r["final_cif"],"target_ef":r["target_eform"],"target_gap":r["target_gap"],
            "elements_for_pseudopotential":r["elements"],"inclusion_probability":pi,"authorization":"NOT_AUTHORIZED",
            "execution_status":"BLOCKED_VALIDATED_EXECUTABLE_AND_PSEUDOPOTENTIALS", "executed":False,
            "solver_version":"","reference_set_sha":"","pseudopotential_sha_manifest":""}


def assess(design,n,len_frame,picked):
    chemical=Counter(r["complexity"] for r in picked)
    novelty=Counter(r["novelty_category_on_structure"] for r in picked)
    distance=Counter(r["distance_tercile"] for r in picked)
    n_el=len({e for r in picked for e in r["elements"].split(";")})
    classes=[COST[r["complexity"]] for r in picked]
    lo=sum(c*l for c,l,_ in classes)
    hi=sum(c*h for c,_,h in classes)
    metrics=dict(design=design,n=n,population=len_frame,n_targets=len({r["target"] for r in picked}),
        n_chemical_systems=len({r["chemical_system"] for r in picked}),
        n_crystal_systems=len({r["actual_crystal_system"] for r in picked if r["actual_crystal_system"]}),
        n_E2=len({r["E2"] for r in picked}),known_count=novelty["A"]+novelty["B"],
        near_C=novelty["C"],unknown_E=novelty["E"],potential_D=novelty["D"],
        low_proxy_distance=distance["low"],medium_proxy_distance=distance["medium"],high_proxy_distance=distance["high"],
        high_model_disagreement=sum(r["disagreement_top"] for r in picked),actual_dft_labels=0,actual_hit_rate="",
        wilson_halfwidth_p50=1.959964/(2*sqrt(n+1.959964**2)))
    budget=dict(design=design,n=n,candidate_core_hours_low=lo,candidate_core_hours_high=hi,
        candidate_serial_wall_hours_low=sum(l for _,l,_ in classes),candidate_serial_wall_hours_high=sum(h for _,_,h in classes),
        element_reference_n=n_el,element_reference_core_hours_low=12*n_el,element_reference_core_hours_high=96*n_el,
        total_without_hull_core_hours_low=lo+12*n_el,total_without_hull_core_hours_high=hi+96*n_el,
        light=chemical["light"],transition=chemical["transition"],heavy_or_f_block=chemical["heavy_or_f_block"],
        competition_phase_cost="UNESTIMATED",current_environment_certified_capacity=0,
        cost_source="CPU core-hour arithmetic; not benchmark measurement")
    return metrics,budget


def main():
    candidates,full=frame(load_csv(OUT/"audit/Candidate_Master_Table.csv"))
    details,alloc,stats,budgets,tasks,ef,gap=[],[],[],[],[],[],[]
    for design in DESIGNS:
        strata=defaultdict(list)
        for r in candidates:
            strata[r["target"]+"/"+r[design]].append(r)
        for n in SIZES:
            picked=[]
            quotas=allocation(strata,n)
            for stratum,g in sorted(strata.items()):
                size=quotas[stratum]
                seed=int(digest(f"{SEED}|{design}|{n}|{stratum}".encode())[:16],16)
                pi=size/len(g)
                selected=set(np.random.default_rng(seed).choice(len(g),size=size,replace=False).tolist())
                alloc.append(dict(design=design,n=n,stratum=stratum,N_h=len(g),n_h=size,inclusion=pi,seed=seed))
                for i,r in enumerate(g):
                    details.append(dict(design=design,n=n,stratum=stratum,request_id=r["request_id"],
                        structure_id=r["Independent_Structure_ID"],CIF_ID=r["CIF_ID"],selected=i in selected,pi=pi,
                        proxy_distance=r["distance"],proxy_disagreement=r["proxy_disagreement"],
                        true_ensemble_uncertainty=None,novelty=r["novelty_category_on_structure"]))
                    if i not in selected:
                        continue
                    picked.append(r)
                    tasks.append(task_manifest(r,f"{design}:{n}",pi))
                    if n==20 and design=="A_RANDOM":
                        identity=dict(request_id=r["request_id"],structure_id=r["Independent_Structure_ID"],
                            CIF_ID=r["CIF_ID"],pi=pi,comparable_L3_pair=False,DFT_status="MISSING_NOT_RUN")
                        ef.append({**identity,"NequIP_formation_energy_eV_per_atom":r["terminal_formation_energy_ml_eV_atom"],
                                   "DFT_formation_energy_eV_per_atom":"","paired_error":""})
                        gap.append({**identity,"JARVIS_ALIGNN_gap_eV":r["terminal_bandgap_alignn_eV"],
                                    "DFT_Kohn_Sham_gap_eV":"","paired_error":""})
            assert len(picked)==len({r["Independent_Structure_ID"] for r in picked})==n
            m,b=assess(design,n,len(candidates),picked)
            stats.append(m)
            budgets.append(b)
    write_csv(OUT/"sampling/Stratified_Candidates.csv",details)
    write_csv(OUT/"sampling/Stratum_Allocation.csv",alloc)
    write_csv(OUT/"sampling/Sampling_Statistics.csv",stats)
    write_csv(OUT/"dft_protocol/Budget_Scenarios.csv",budgets)
    write_csv(OUT/"dft_protocol/DFT_Input_Manifest.csv",tasks)
    write_csv(OUT/"mlip_dft_comparison/Formation_Energy_Comparison.csv",ef)
    write_csv(OUT/"mlip_dft_comparison/Bandgap_Comparison.csv",gap)
    info={"seed":SEED,"primary_proposal":"A_RANDOM:20, pending infrastructure pilot and explicit authorization",
          "legacy_strict_structure_n":full,"legacy_proxy_frame_n":len(candidates),
          "legacy_cross_proxy_disagreement_n":sum(r["proxy_disagreement"] is not None for r in candidates),
          "future_dft_sampling_authorized":False,"targets":dict(Counter(r["target"] for r in candidates))}
    write_json(OUT/"sampling/plan_summary.json",info)
    print(info,flush=True)

if __name__=="__main__":
    main()
