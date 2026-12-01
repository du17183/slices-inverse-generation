"""Exact-subset conflict proofs with frozen C4 bounds and paired CPU timing."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import hashlib
import time
import warnings
import sys

import numpy as np
from pymatgen.core import Structure

import calibrate_certificates as model
from certify import EPS,detect,limits,lift_paths,proof,validate,witness
from objective import nominal,read_terms
from p21_common import direct_graph,graph_from_edges,neighbors,parse_text,slot_keys
from p22_data import arm_data,calibration,cohort,geometry
from p24_common import OUT,P23,manifest,read,rows,save,sha,store,verified,jdump
from periodic_graph_validator import edge_key
from route import rebuild_model,matched_fit

ARMS=("C0","C1","C2","C3")
REPS=5
SCOPE="C4_FIXED_L_S0_GAUGE_PLUS_MINUS_0.35_FRAC_SAME_INTERVALS"


def root(n):
    return tuple(-v for v in n)


def inputs():
    seq=[]
    for x in rows(verified(P23,"results/p23/calibration_dataset.csv")):
        if x["subset"]=="calibration":
            continue
        exp=[e["status"] for e in rows(verified(P23,"results/p23/"+("heldout_test" if x["subset"]=="heldout" else
            "certificate_validation")+".csv")) if e["strategy"]=="C4" and e["id"]==x["id"]][0]
        seq.append(dict(panel=x["subset"],id=x["id"],expect=exp,item=x))
    from p22_data import cohort
    ids,_,_,controls=cohort()
    routes=rows(verified(P23,"results/p23/routing_efficiency.csv"))
    assert len(routes)==120
    for q in routes:
        i=q["id"]
        panel="degenerate" if q["status_initial"]=="DEGENERATE" else "legacy_control" if i in controls else "generated"
        seq.append(dict(panel=panel,id=i,expect=q["status_initial"]))
    assert len(seq)==168
    return seq


def convert(k):
    id=k["id"]
    if k["panel"] in ("heldout","validation"):
        item=k["item"]
        loc=verified(P23,"results/p23/"+item["encoding_asset"])
        a=read(loc)
        s=Structure.from_dict(a["encoding_cell"])
        g=graph_from_edges(a["species"],a["edges"])
        return s,g,list(slot_keys(g)),None,a["crystal_system"],a["space_group"],a["source_slices"]
    row=manifest()[id+"-S0"]
    s,_,g,es,bundle,_,_=arm_data(id)
    return s,g,es,read_terms(bundle) if bundle else None,row["target_system"],None,row["text"]


def input_check(s,g,es,formally_degenerate):
    frac=s.frac_coords
    if not (len(s)==len(g.symbols) and es and np.isfinite(frac).all() and np.isfinite(s.lattice.matrix).all()
            and s.volume>1e-10 and all(0<=i<len(s) and 0<=j<len(s) and (i!=j or any(n)) and
                len(n)==3 and all(isinstance(t,(int,np.integer)) for t in n) for i,j,n in es)):
        return "INPUT_ERROR"
    if formally_degenerate:
        return "DEGENERATE"
    _,_,_,d=s.get_neighbor_list(.50)
    if len(d) and float(min(d))<=1e-8:
        return "DEGENERATE"
    return None


def tier_one(s,edges):
    x=s.frac_coords
    L=s.lattice.matrix
    adj=defaultdict(list)
    for k,(i,j,n,lo,hi) in enumerate(edges):
        a,b=limits(x,L,i,j,n)
        tag="FIXED_SELF_IMAGE" if i==j else "BOX_EDGE"
        p=proof(tag+"_TOO_LONG",a,hi+.02,["coordinate_domain","edge_upper"],
                pair=edge_key(i,j,n),edge_id=k)
        if p:
            return p
        p=proof(tag+"_TOO_SHORT",max(0.,lo-.02),b,["coordinate_domain","edge_lower"],
                pair=edge_key(i,j,n),edge_id=k)
        if p:
            return p
        if i==j and max(map(abs,n))<=2:
            p=proof("LIFT_PERIODIC_CLOSURE",np.linalg.norm(np.asarray(n)@L),hi+.02,
                    ["fixed_lattice",f"edge_upper:{k}"],pair=edge_key(i,j,n),path=((k,i,j,n),),
                    path_start=i,path_end=j,path_translation=n)
            if p:
                return p
        if max(map(abs,n))<=2:
            adj[(i,j)].append((k,n,hi+.02))
            adj[(j,i)].append((k,root(n),hi+.02))
    # Two differently translated parallel edges form a two-step period.
    for (i,j),opts in adj.items():
        if i>j:
            continue
        for (a,n,u),(b,m,v) in combinations(opts,2):
            t=tuple(x-y for x,y in zip(n,m,strict=True))
            if not any(t) or max(map(abs,t))>2:
                continue
            req=np.linalg.norm(np.asarray(t)@L)
            p=proof("LIFT_PERIODIC_CLOSURE",req,u+v,["fixed_lattice",f"edge_upper:{a}",f"edge_upper:{b}"],
                    pair=edge_key(i,i,t),path=((a,i,j,n),(b,j,i,root(m))),path_start=i,path_end=i,path_translation=t)
            if p:
                return p
    return None


def tier_two(s,edges,ratio):
    rad=nominal([x.symbol for x in s.species])
    lat=s.lattice.matrix
    xyz=s.frac_coords
    lookup={edge_key(i,j,n):(k,max(0.,lo-.02),hi+.02) for k,(i,j,n,lo,hi) in enumerate(edges)}
    for k,(i,j,n,lo,hi) in enumerate(edges):
        part=edge_key(i,j,n)
        p=proof("ECONN_CUTOFF_CONFLICT",limits(xyz,lat,i,j,n)[0],10.,
                ["coordinate_domain","native_cutoff"],pair=part,edge_id=k)
        if p:
            return p
        req=max(.50,ratio*(rad[i]+rad[j]))-.02
        p=proof("EDGE_COLLISION_INTERVAL_CONFLICT",req,hi+.02,["collision_lower","edge_upper"],pair=part,edge_id=k)
        if p:
            return p
    for i,j,n in neighbors(s,max(.50,2*ratio*max(rad))):
        req=max(.50,ratio*(rad[i]+rad[j]))-.02
        p=proof("FIXED_IMAGE_COLLISION" if i==j else "BOX_COLLISION",req,limits(xyz,lat,i,j,n)[1],
                ["collision_lower","coordinate_domain"],pair=(i,j,n),is_target=(i,j,n) in lookup)
        if p:
            return p
    ext=[(i,j,n,max(0.,lo-.02),hi+.02) for i,j,n,lo,hi in edges]
    for i,j,n,u,path in lift_paths(ext,cap=3):
        pair=edge_key(i,j,n)
        k,lo,hi=lookup.get(pair,(None,0.,None))
        common=dict(pair=pair,path=path,path_start=i,path_end=j,path_translation=n)
        bound=[f"edge_upper:{x[0]}" for x in path]
        if i==j and any(n):
            p=proof("LIFT_PERIODIC_CLOSURE",np.linalg.norm(np.asarray(n)@lat),u,["fixed_lattice",*bound],**common)
            if p:
                return p
        if k is not None and len(path)>1 and all(a[0]!=k for a in path):
            p=proof("LIFT_TRIANGLE" if len(path)==2 else "LIFT_ALTERNATIVE_PATH",
                    lo,u,["edge_lower",*bound],edge_id=k,**common)
            if p:
                return p
        if k is None and (i!=j or any(n)):
            p=proof("LIFT_NONEDGE_COLLISION",max(.50,ratio*(rad[i]+rad[j]))-.02,u,
                    ["collision_lower",*bound],**common)
            if p:
                return p
    return None


def classify(arm,s,g,es,sy,sg,bands,ratio,edges,degen):
    trace=[]
    result=proof_=found=None
    if arm!="C0":
        start=time.perf_counter_ns()
        result=input_check(s,g,es,degen)
        trace.append(("T0",time.perf_counter_ns()-start,result or "INPUT_VALID"))
        if result:
            return result,trace,proof_,found
    elif degen:
        return "DEGENERATE",[("ARCHIVE_DEGENERATE",0,"DEGENERATE")],None,None
    tiers=(("T1",tier_one),) if arm=="C2" else (("T1",tier_one),("T2",tier_two)) if arm=="C3" else ()
    for tag,fun in tiers:
        st=time.perf_counter_ns()
        proof_=fun(s,edges,ratio) if tag=="T2" else fun(s,edges)
        if proof_ is not None:
            validate(proof_,s,edges,ratio)
        trace.append((tag,time.perf_counter_ns()-st,proof_["kind"] if proof_ else "UNRESOLVED"))
        if proof_:
            return "BOUNDED_CONFLICT",trace,proof_,None
    st=time.perf_counter_ns()
    found=witness(s,s,g,es,bands,ratio,sy,sg)
    proofs=[] if found else detect(s,edges,ratio)
    for p in proofs:
        validate(p,s,edges,ratio)
    proof_=proofs[0] if proofs else None
    result="FOUND" if found else "BOUNDED_CONFLICT" if proof_ else "UNKNOWN"
    trace.append(("T3",time.perf_counter_ns()-st,result))
    return result,trace,proof_,found


def evaluate(task):
    row,reps=task
    id,panel=row["id"],row["panel"]
    s,g,es,terms,sy,sg,source=convert(row)
    bands,ratio=model.get_bands("C4",g,es)
    assert all(b for b in bands)
    edges=[(*e,b[0],b[1]) for e,b in zip(es,bands,strict=True)]
    assembled=[]
    traces=[]
    receipt={}
    eligible=panel in ("generated","legacy_control")
    for rep in range(reps):
        order=ARMS[rep%4:]+ARMS[:rep%4]
        # This cost is shared by unknown arms in the same repetition.
        if eligible:
            end,solve,goal=matched_fit(s,g,es,terms,bands,ratio)
            st=time.perf_counter()
            w=witness(end,s,g,es,bands,ratio,sy)
            if not w:
                from periodic_relation import relation
                relation(g,direct_graph(end))
            solve+=time.perf_counter()-st
        else:
            solve=goal=0
            w=None
        for arm in order:
            t=time.perf_counter_ns()
            final,trace,p,found=classify(arm,s,g,es,sy,sg,bands,ratio,edges,panel=="degenerate")
            total=(time.perf_counter_ns()-t)*1e-9
            if final!=row["expect"]:
                raise RuntimeError(f"Frozen C4 disagreement {id} rep={rep} arm={arm}: {final} expected={row['expect']}")
            if w and final=="BOUNDED_CONFLICT":
                raise ValueError(f"in-domain witness contradicts proof: {id}")
            uses=eligible and final=="UNKNOWN"
            assembled.append(dict(id=id,panel=panel,arm=arm,repeat=rep,status=final,expected=row["expect"],
                certificate_seconds=total,solver_seconds=solve if uses else 0.,total_seconds=total+(solve if uses else 0.),
                goal_calls=goal if uses else 0,solver_calls=int(uses),matched_uniform_seconds=solve,
                matched_uniform_goal_calls=goal,early_stop=trace[-1][0] in ("T1","T2"),
                domain_witness=bool(found or (uses and w))))
            for stage,ns,why in trace:
                traces.append(dict(id=id,panel=panel,arm=arm,repeat=rep,tier=stage,seconds=ns*1e-9,reason=why,final=final))
            if rep==0 and (p or found):
                receipt[arm]=dict(proof=p,found=found,tier=trace[-1][0])
    pack=dict(id=id,panel=panel,scope=SCOPE,source_slices=source,anchor=s.as_dict(),proof_edges=edges,
          ratio=ratio,coordinate_box=.35,pinned_atom=0,interval_AND_contact_tolerance_A=.02,
          float64_comparison_slack_A=EPS,verifier="p22 certify.validate",proofs_checked=receipt,
          interval_sha=sha(OUT/"C4_identity/calibrated_intervals.csv"))
    return assembled,traces,pack


def rank(s):
    return hashlib.sha256(("p24-a:"+s).encode()).hexdigest()


def run(which):
    warnings.filterwarnings("ignore")
    rebuild_model()
    calibration()
    data=inputs()
    if which=="pilot":
        pick=[]
        pick += [d for d in data if d["panel"]=="heldout" or (d["panel"]=="validation" and d["expect"]=="UNKNOWN")]
        for expected in ("BOUNDED_CONFLICT","UNKNOWN","DEGENERATE"):
            n=2 if expected=="DEGENERATE" else 4
            pick+=sorted([d for d in data if d["panel"] in ("generated","degenerate") and d["expect"]==expected],
                         key=lambda d:rank(d["id"]))[:n]
        selected=pick
        reps=1
    else:
        assert read(OUT/"A_pilot_summary.json")["pass"]
        selected=data
        reps=REPS
    folder=OUT/("pilot_certificate_witnesses" if which=="pilot" else "certificate_witnesses")
    folder.mkdir()
    result,trace=[],[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for a,b,c in pool.map(evaluate,[(d,reps) for d in selected],chunksize=1):
            result+=a
            trace+=b
            if c["proofs_checked"]:
                save(folder/(c["panel"]+"_"+c["id"]+".json"),c)
    if which=="pilot":
        store(OUT/"A_pilot_metrics.csv",result)
        store(OUT/"A_pilot_stage_trace.csv",trace)
        save(OUT/"A_pilot_summary.json",{"pass":True,"n_inputs":len(selected),"states":Counter(d["expect"] for d in selected)})
        print("pilot PASS",len(selected),flush=True)
        return
    store(OUT/"tiered_certificate_metrics.csv",result)
    store(OUT/"certificate_stage_trace.csv",trace)
    store(OUT/"certificate_validation.csv",[r for r in result if r["panel"] in ("heldout","validation") and r["repeat"]==0])
    summarized={}
    timed=[q for q in result if q["panel"] in ("generated","legacy_control")]
    members=sorted(set((r["panel"],r["id"]) for r in timed))
    for arm in ARMS:
        summary=[]
        for rep in range(REPS):
            sub=[r for r in timed if r["repeat"]==rep and r["arm"]==arm]
            summary.append(dict(repeat=rep,cert_s=sum(r["certificate_seconds"] for r in sub),
                solver_s=sum(r["solver_seconds"] for r in sub),total_s=sum(r["total_seconds"] for r in sub),
                calls=sum(r["goal_calls"] for r in sub),solver_calls=sum(r["solver_calls"] for r in sub),
                uniform_s=sum(r["matched_uniform_seconds"] for r in sub),uniform_calls=sum(
                    r["matched_uniform_goal_calls"] for r in sub)))
        summarized[arm]=summary
    c0,c3=summarized["C0"],summarized["C3"]
    gain=[dict(rep=i,cert_gain=1-b["cert_s"]/a["cert_s"],relative_to_C0=1-b["total_s"]/a["total_s"],
               relative_to_uniform=1-b["total_s"]/b["uniform_s"]) for i,(a,b) in enumerate(zip(c0,c3,strict=True))]
    by_state={k:Counter(r["status"] for r in result if r["panel"]==k and r["arm"]=="C0" and r["repeat"]==0)
              for k in ("heldout","validation","generated","legacy_control","degenerate")}
    early={arm:Counter(r["tier"] for r in trace if r["repeat"]==0 and r["arm"]==arm and r["final"]=="BOUNDED_CONFLICT"
                             and r["reason"]!="UNRESOLVED" and r["tier"]!="T0") for arm in ARMS}
    by_tier=[dict(arm=aa,tier=tt,count=sum(r["arm"]==aa and r["tier"]==tt for r in trace),
                    seconds=sum(r["seconds"] for r in trace if r["arm"]==aa and r["tier"]==tt),
                    early_stop=sum(r["arm"]==aa and r["tier"]==tt and r["reason"]!="UNRESOLVED"
                         and tt in ("T1","T2") for r in trace)) for aa in ARMS
                    for tt in ("ARCHIVE_DEGENERATE","T0","T1","T2","T3")]
    store(OUT/"certificate_tier_summary.csv",by_tier)
    summary=dict(states=by_state,repeat_totals=summarized,gain=gain,early=early,n_units=len(result),
                 exact_agreement=True,n_timing_inputs=len(members),
                 pass_A_certificate=all(r["cert_gain"]>0 and r["relative_to_C0"]>0 for r in gain),
                 pass_A_vs_uniform=all(r["relative_to_uniform"]>0 for r in gain))
    save(OUT/"A_summary.json",summary)
    print(jdump(summary))


if __name__=="__main__":
    run(sys.argv[1])
