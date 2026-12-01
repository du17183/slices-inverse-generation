"""Full directed neighbor candidates and local competition diagnostics."""
import csv
import hashlib
import io
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from collections import namedtuple
import traceback

import numpy as np
from pymatgen.analysis.local_env import EconNN
from periodic_graph_validator import edge_key
from p21_common import direct_graph,gkeys,manifest,slot_keys,vectors
from p22_data import OUT,arm_data,calibration,cohort,geometry,recs,save,store,jdump,aligned_graph
from econn_exact import directional,K,key_set


CANDIDATE_FIELDS=("id","stage","subset","i","j","n","element_i","element_j","distance_A","MEFIR_A","score",
                  "center_threshold_A","is_candidate","picked_at_center","in_final_graph","target","in_target_band")


Candidate=namedtuple("Candidate",CANDIDATE_FIELDS)

def both(g):
    return sorted({e for i,j,n in slot_keys(g) for e in ((i,j,n),(j,i,tuple(-t for t in n)))})


@lru_cache
def setup(cid):
    return arm_data(cid)


def task(work):
    cid,stage=work
    row=manifest()[cid+("-original" if stage=="original" else "-S0")]
    ident=dict(id=cid,stage=stage,subset=row["subset"])
    try:
        s=geometry(cid,stage)
        origin=aligned_graph(row)
        goal=gkeys(origin)
        bands={}
        if stage!="original":
            _,_,_,es,_,limits,_=setup(cid)
            bands={edge_key(*e):b[:2] for e,b in zip(es,limits,strict=True)}
        i,j,n,d,w,k,r=directional(s)
        # Verify the entire selected directed inventory and each native score.
        finder=EconNN()
        native={}
        for a,infos in enumerate(finder.get_all_nn_info(s)):
            native.update({(a,rec["site_index"],tuple(map(int,rec["image"]))):rec["weight"] for rec in infos})
        calculated={(int(a),int(b),tuple(v)):float(vv) for a,b,v,vv in zip(i[k],j[k],n[k],w[k],strict=True)}
        m=set(calculated)^set(native)
        official=gkeys(direct_graph(s))
        final=key_set(i,j,n,k)
        emax=max((abs(calculated[key]-native[key]) for key in calculated.keys()&native.keys()),default=0.)
        if m or official!=final or emax>1e-9:
            raise ValueError(f"native comparison mismatch: directed={len(m)} undirected={len(final^official)} max_w_err={emax}")
        local=defaultdict(list)
        cand=[]
        fail=[]
        remaining=set(both(origin))
        def record(a,b,v,l,score,selected,candidate):
            a,b=int(a),int(b)
            v=tuple(v)
            key=edge_key(a,b,v)
            target=key in goal
            band=bands.get(key)
            inside=None if band is None else bool(band[0]-.02<=l<=band[1]+.02)
            item=Candidate(cid,stage,row["subset"],a,b,jdump(v),origin.symbols[a],origin.symbols[b],round(float(l),9),
                  float(r[a]),score,min(10.,K*r[a]),candidate,selected,key in final,target,inside)
            cand.append(item)
            local[a].append(item)
            remaining.discard((a,b,v))
        for a,b,v,length,score,selected in zip(i,j,n,d,w,k,strict=True):
            record(a,b,v,length,float(score),bool(selected),True)
        for a,b,v in sorted(remaining):
            length=float(np.linalg.norm((s.frac_coords[b]-s.frac_coords[a]+np.asarray(v))@s.lattice.matrix))
            record(a,b,v,length,None,False,False)
        centers=[]
        for a, entries in local.items():
            ti=[q for q in entries if q.target]
            c=[q for q in entries if q.picked_at_center and not q.target]
            unchosen=[q for q in ti if not q.picked_at_center]
            out=dict(**ident,center=a,element=origin.symbols[a],MEFIR_A=r[a],threshold_A=min(10.,K*r[a]),
                     n_candidates=sum(q.is_candidate for q in entries),n_target=len(ti),
                     n_picked=sum(q.picked_at_center for q in entries),
                     n_target_selected=sum(q.picked_at_center for q in ti),
                     n_target_recovered=sum(q.in_final_graph for q in ti),
                     n_target_unselected=len(unchosen),n_false_directions=len(c),
                     n_false_final_directions=sum(q.in_final_graph and not q.target for q in entries))
            comparator=min(c,key=lambda q:(q.distance_A,q.j,q.n)) if c else None
            diffs=[]
            for q in unchosen:
                if q.in_final_graph:
                    continue
                dist_gap=q.distance_A-comparator.distance_A if comparator else None
                score_gap=q.score-comparator.score if comparator and q.score is not None else None
                diffs.append((dist_gap,score_gap))
                if q.in_target_band is True:
                    fail.append(dict(**ident,center=a,target_j=q.j,target_n=q.n,
                        target_pair=q.element_i+"/"+q.element_j,target_distance=q.distance_A,target_score=q.score,
                        in_band=True,MEFIR_A=r[a],threshold_A=min(10.,K*r[a]),out_of_cutoff=not q.is_candidate,
                        competitor_j=comparator.j if comparator else None,
                        competitor_n=comparator.n if comparator else None,
                        competitor_distance=comparator.distance_A if comparator else None,
                        competitor_score=comparator.score if comparator else None,
                        target_minus_competitor_A=dist_gap,target_minus_competitor_score=score_gap,
                        same_pair_other_image=bool(comparator and comparator.j==q.j and comparator.n!=q.n)))
            distances=[d[0] for d in diffs if d[0] is not None]
            out["mean_missed_minus_shortest_false_A"]=np.mean(distances) if distances else None
            values=[d[1] for d in diffs if d[1] is not None]
            out["mean_missed_minus_best_false_score"]=np.mean(values) if values else None
            centers.append(out)
        return cand,centers,fail,dict(**ident,status="PASS",n_candidates=len(cand),native_score_max_diff=emax)
    except Exception as exc:
        return [],[],[],dict(**ident,status="FAILED",error=repr(exc),traceback=traceback.format_exc())


def main():
    ids,focus,conflicts,controls=cohort()
    calibration()
    tasks=[(cid,stage) for cid in focus for stage in ("R3","R0","R1")]
    tasks +=[(cid,stage) for cid in ids if cid not in focus for stage in ("R0","R1","R3")]
    tasks +=[(cid,"original") for cid in controls]
    centers,fail,summary=[],[],[]
    path=OUT/"local_neighbor_candidates.csv"
    reuse=os.environ.get("P22A_REUSE_CANDIDATES")=="1"
    digest=hashlib.sha256()
    class WriteAndHash:
        def __init__(self, stream):
            self.stream=stream
        def write(self, text):
            digest.update(text.encode())
            if self.stream:
                self.stream.write(text)
    from contextlib import nullcontext
    from p22_data import sha
    ctx=nullcontext() if reuse else path.open("x",newline="")
    with ctx as f, ProcessPoolExecutor(max_workers=8) as pool:
        writer=csv.writer(WriteAndHash(f))
        writer.writerow(CANDIDATE_FIELDS)
        for a,b,c,d in pool.map(task,tasks,chunksize=1):
            writer.writerows(a)
            centers.extend(b)
            fail.extend(c)
            summary.append(d)
    assert digest.hexdigest()==sha(path),"raw candidate bytes differ"
    store(OUT/"local_neighbor_competition.csv",centers)
    store(OUT/"neighbor_selection_failure_cases.csv",fail or [{"status":"NONE"}])
    store(OUT/"neighbor_audit_status.csv",summary)
    fixed=[r for r in fail if r["stage"]=="R3" and r["id"] in focus]
    counts=dict(audited=len(summary),status=Counter(q["status"] for q in summary),all_rows=sum(q.get("n_candidates",0) for q in summary),
                max_score_error=max(q.get("native_score_max_diff",0.) for q in summary),
                focused=focus,focused_missed_directions=len(fixed),focused_with_selected_competition=sum(
                    r["competitor_j"] is not None for r in fixed),same_site_other_mirror=sum(r["same_pair_other_image"] for r in fixed),
                focused_outside_cutoff=sum(r["out_of_cutoff"] for r in fixed))
    save(OUT/"A_summary.json",counts)
    print(jdump(counts))
    if any(q["status"]!="PASS" for q in summary):
        raise RuntimeError("Directional semantics gate failed. Inspect archived mismatches before C.")


if __name__=="__main__":
    main()
