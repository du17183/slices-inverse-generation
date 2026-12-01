"""Check allocation completeness and recover the paired edge changes for positive controls."""
from collections import Counter, defaultdict
import csv

import numpy as np
from pymatgen.core import Structure

from p21_common import OUT,edge_key,read,rows,save,sha,store,vectors


def paired_changes(all_points):
    tab={(q["candidate_id"],q["arm"]):q for q in all_points}
    recovered={(cid,arm) for (cid,arm),q in tab.items() if arm in ("R2","R3")
        and q["relation"]=="EQUIVALENT" and tab[cid,"R0"]["relation"].startswith("DIFFERENT")}
    result=[]
    nearby=defaultdict(set)
    with (OUT/"edge_distance_distribution.csv").open() as f:
        for row in csv.DictReader(f):
            cid,arm=row["candidate_id"],row["arm"]
            if (cid,arm) not in recovered and not (arm=="R0" and any(v[0]==cid for v in recovered)):
                continue
            import json
            edge=edge_key(int(row["i"]),int(row["j"]),tuple(json.loads(row["n"])))
            nearby[cid,arm,row["type"]].add(edge)
    for cid,arm in sorted(recovered):
        a,b=(Structure.from_dict(read(OUT/tab[cid,c]["structure_path"])) for c in ("R0",arm))
        for kind in ("SOURCE_EDGE","NEAR_CANDIDATE_NONEDGE"):
            edge_union=sorted(nearby[cid,"R0",kind]|nearby[cid,arm,kind])
            src,dst=[np.linalg.norm(vectors(edge_union,s.frac_coords,s.lattice.matrix),axis=1) for s in (a,b)]
            if len(src):
                result.append(dict(candidate_id=cid,arm=arm,type=kind,n=len(src),before_mean_A=src.mean(),
                  after_mean_A=dst.mean(),before_median_A=np.median(src),after_median_A=np.median(dst),
                  mean_paired_change_A=(dst-src).mean()))
    store(OUT/"positive_control_paired_distances.csv",result)
    return recovered


def main():
    a=read(OUT/"A_summary.json")
    assert a["edge_rows"]==10640 and a["target_rows"]==9858
    assert a["mapping"]=={"PASS":262,"UNSUPPORTED_TRAJECTORY_GAUGE":44}
    all_points=read(OUT/"pilot_results.json")+read(OUT/"expansion_results.json")
    strict=read(OUT/"variable_matched_results.json")
    b=all_points+strict
    assert len(all_points)==530 and len(strict)==24 and len({q["structure_path"] for q in b})==554
    assert read(OUT/"pilot_gate.json")["pass_gate"] and len(rows(OUT/"technical_unevaluable.csv"))==14
    for q in b:
        t=OUT/q["structure_path"]
        obj=Structure.from_dict(read(t))
        assert obj.volume>0. and np.isfinite(obj.frac_coords).all()
    original=read(OUT/"mlip_results.json")
    extra=read(OUT/"mlip_matched_results.json")
    nhist=sum(q["evidence"]=="ARCHIVED_MATCHED_OAM_S_L" for q in original)
    assert nhist==212
    expected={(q["candidate_id"],q["arm"]) for q in all_points}
    scored={(q["candidate_id"],q["arm"]) for q in original if q["arm"]!="R3V"}
    assert scored==expected and len(extra)==len(strict)
    for q in original+extra:
        slots=q["candidate_id"]+"_"+q["arm"]
        if q.get("endpoint_sha"):
            candidate_files=list(OUT.glob("*_structures/"+slots+".json"))
            assert any(sha(p)==q["endpoint_sha"] for p in candidate_files)
    starts=rows(OUT/"multistart_initial_conditions.csv")
    ends=rows(OUT/"multistart_minima.csv")
    assert len(starts)==len(ends)==36
    key=lambda q:(q["anchor"],q["seed_block"],q["index"])
    assert len({key(q) for q in starts})==36 and {key(q) for q in starts}=={key(q) for q in ends}
    assert sum(q["passes_energy"]=="True" for q in ends)==34
    for q in ends:
        for stage in ("start","end"):
            s=Structure.from_dict(read(OUT/"multistart_structures"/("_".join(key(q))+"_"+stage+".json")))
            assert s.volume>0. and np.isfinite(s.frac_coords).all()
    d=read(OUT/"D_summary.json")
    assert all(q["classes"]==1 and q["in_both_blocks"]==1 for q in d.values())
    converged=[]
    for q in all_points:
        st=q.get("native_stop_status",{})
        if q["arm"]=="R1" and st.get("convergence") in ("True","False"):
            match=next(z for z in all_points if z["candidate_id"]==q["candidate_id"] and z["arm"]=="R3")
            converged.append(dict(candidate_id=q["candidate_id"],subset=q["subset"],
                archived_convergence=st["convergence"]=="True", stop_condition=st.get("stop_reason"),
                archived_iterations=st.get("iterations"),R3_convergence=match["converged"]))
    store(OUT/"native_convergence_crosscheck.csv",converged)
    pos=paired_changes(all_points)
    receipt=dict(a_verified=262,technical_unevaluable=14,fixed_endpoints=530,symmetry_paired_endpoints=24,
                 mlip_fixed_and_original_variable=len(original),mlip_matched=len(extra),
                 multistart_endpoints=36,multistart_passed=34,paired_added_recoveries=[list(x) for x in sorted(pos)],
                 native_convergence_subsets=Counter(q["subset"] for q in converged),
                 native_convergence_transitions=Counter(q["subset"]+":"+str(q["R3_convergence"]) for q in converged))
    save(OUT/"delivery_verification.json",receipt)
    print(receipt)


if __name__=="__main__":
    main()
