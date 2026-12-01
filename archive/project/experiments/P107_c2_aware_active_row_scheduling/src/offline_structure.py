"""Reuse the frozen P96 endpoint contract on a completed, equivalent formal panel."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time
import numpy as np
from common107 import *

def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("P96 requires CUDA disabled")
    if read(MANIFEST/"formal_result.json")["status"]!="PASS":
        raise RuntimeError("Endpoint comparison did not pass")
    import reconstruct97 as native
    from geometry38 import metric, profile
    from reference65 import matcher,pair
    from match97 import references
    import graph65
    from rematch96 import common_bank
    from pymatgen.core import Structure
    from resample65 import catalogue

    source=HERE/"generated/formal"
    reps=[read(source/f"rep{i}"/"B0"/"requests.json") for i in range(3)]
    def key(x):return x["request_id"],x["token_ids"],x["terminal"],x["slices"]
    assert all(list(map(key,r))==list(map(key,reps[0])) for r in reps[1:])
    panel=reps[0]
    assert len(panel)==240 and len({r["request_id"] for r in panel})==240
    native.H=HERE/"cif"
    native.T=HERE/"cif"
    native.local=threading.local()
    native.mutex=threading.Lock()
    native.supervisors=[]
    started=time.perf_counter()
    native.copies()
    inputs=[r|dict(method="P107-paired",cohort_seed=10401,weight_sha=r["checkpoint_sha"]) for r in panel]
    workers=16
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i,result in enumerate(pool.map(lambda x:native.job("formal_once",x),inputs)):
                if (i+1)%30==0:print("P96",i+1,len(inputs),result,flush=True)
    finally:
        for g in native.supervisors:g.stop()
    backend_wall=time.perf_counter()-started
    raw=[]
    bank=common_bank()
    prior=defaultdict(list)
    graphs=defaultdict(list)
    m=matcher()
    proof_profiles=[]
    matching=time.perf_counter()
    for j,r in enumerate(inputs):
        p=HERE/"cif/reconstruction/formal_once"/f"{j:04d}"/"receipt.json"
        q=read(p)
        assert q["sample_id"]==r["sample_id"] and q["request_id"]==r["request_id"]
        assert q["input_sha256"]==digest(r["slices"])
        q.update(ref={"common":None},ref_unknown=[],assoc=[],reasonable=q["status"]=="UNIQUE_CIF",hit=False,
                 associated_reports=[],e2_state=None,e2_unknown=[])
        if q["reasonable"]:
            assert sha(q["structure_json"])==q["structure_sha256"] and sha(q["cif"])==q["cif_sha256"]
            st=Structure.from_dict(read(q["structure_json"]))
            name=st.composition.reduced_formula
            q["ref"],q["ref_unknown"],q["reference_errors"]=references(m,st,name)
            for i,p in prior[name]:
                try: outcome,one=pair(m,st,p)
                except (ValueError,RuntimeError,TypeError,ArithmeticError,IndexError) as exc:
                    q["associated_reports"].append([i,repr(exc)])
                    continue
                if outcome:q["assoc"].append(i)
                if one:q["associated_reports"].append([i,"one_direction_only"])
            prior[name].append((j,st))
            q["representative_for_geometry"]=not q["assoc"]
            if q["representative_for_geometry"]:
                try:proof_profiles.append(profile(st))
                except (ValueError,RuntimeError,TypeError,ArithmeticError,IndexError) as exc:q["profile_failure"]=repr(exc)
            try:
                g=graph65.graph(r["slices"])
                for i,old in graphs[g.bucket]:
                    state=graph65.equivalent(g,old).verdict
                    if state=="EQUAL":
                        q["e2_state"]=i
                        break
                    if state!="DIFFERENT":q["e2_unknown"].append([i,state])
                else:
                    graphs[g.bucket].append((j,g))
                    q["e2_state"]=j
            except (ValueError,RuntimeError,TypeError,ArithmeticError,KeyError,IndexError) as exc:q["e2_unknown"].append(repr(exc))
        raw.append(q)
    index=np.arange(len(raw),dtype=int)
    counts=catalogue(raw,np.ones((1,len(raw)),dtype=int),index,len(raw),"common")
    exact={k:int(round(counts[k][0]*len(raw)/100)) for k in ("novel","unique","reasonable")}
    save(HERE/"cif/structural_results.json",raw)
    save(MANIFEST/"structural_result.json",
         dict(requests=len(raw),workers=workers,reconstruction_wall_s=backend_wall,matching_wall_s=time.perf_counter()-matching,
              serial_total_cpu_wall_s=time.perf_counter()-started,p96_states=Counter(r["status"] for r in raw),
              e2_classes=sum(map(len,graphs.values())),**exact,ALIGNN="NOT AVAILABLE: same request/endpoint evidence absent",
              P0="NOT AVAILABLE: same request/endpoint evidence absent"))
if __name__=="__main__":
    main()

