"""Runtime and a deterministic connectivity-only witness for downstream interface audit."""
from collections import Counter
import re
import resource
import time

import numpy as np
from common73 import *
from constraints import Grammar
from mask30 import Masks, Prefix
from feasibility73 import classify_candidate, graph_parts
from verify_feasibility73 import clone, from_prefix, native_accept


def component_reps(n, keys):
    parents = list(range(n))
    def find(v):
        while parents[v] != v:
            v = parents[v]
        return v
    for u,v,_ in sorted(keys):
        parents[find(v)] = find(u)
    components = {}
    for i in range(n):
        components.setdefault(find(i), i)
    return sorted(components.values())


def bridge_candidates(archived, grammar, masks):
    eos = archived["first_eos"]
    state = from_prefix(archived["token_ids"][:eos],grammar,masks)
    reps = component_reps(state.n, state.keys)
    remaining = WINDOW-eos
    minimum = 3*(len(reps)-1)+1
    result = dict(sample_id=archived["sample_id"], components=len(reps), eos_position=eos,
                  remaining=remaining, minimum_tokens_for_bridge_and_eos=minimum,
                  graph_necessary_status="FEASIBLE" if remaining>=minimum else "INFEASIBLE")
    if remaining < minimum:
        return result
    for lab in ("ooo","+oo","oo+"):
        if lab not in grammar.stoi:
            continue
        branch = clone(state)
        tail = [x for v in reps[1:] for x in (str(reps[0]),str(v),lab)]+["<"]
        for j,word in enumerate(tail):
            assert grammar.stoi[word] in masks.allowed_ids(branch, remaining-j)
            branch.append(word)
        assert graph_parts(branch.n,branch.keys)[0]==1
        passed,line,_=native_accept(" ".join(branch.words),archived["rng_seed"]+archived["candidate_id"],grammar)
        if passed:
            result.update(native_witness="FEASIBLE", witness=tail, native_checker_line=line)
            return result
    result["native_witness"]="UNKNOWN"
    return result


def main():
    check_cpu()
    started=time.monotonic()
    g=Grammar(vocabularies()[0])
    masks=Masks(g)
    rows={r["sample_id"]:r for r in read(H/"failure_funnel/request_records.json") if r["arm"]=="C2"}
    src=[r for r in lines(H/"manifests/C0_C2_original_generation.jsonl.gz") if r["arm"]=="C2"]
    snap={}
    times=[]
    checked=Counter()
    graph=[]
    for r in src:
        state=Prefix(g)
        for t,token in enumerate(r["token_ids"]):
            remaining=WINDOW-t
            legal=frozenset(masks.allowed_ids(state,remaining))
            if (t+r["candidate_id"])%11==0 or remaining<=10:
                start=time.perf_counter_ns()
                flags=[classify_candidate(state,remaining,legal,x) for x in legal]
                times.append(time.perf_counter_ns()-start)
                checked.update(flags)
                assert flags and "UNKNOWN" not in flags
            state.append(g.itos[token])
            if token==g.stoi["<"]:
                break
        z=rows[r["sample_id"]]
        if z["S4"]=="PASS" and z["graph_components"]>1:
            bridge=bridge_candidates(r,g,masks)
            assert bridge["components"]==z["graph_components"]
            if z["terminal_reason"]=="PERIODIC_MATRIX_DIMENSION_MISMATCH":
                sizes=re.search(r"shapes \((\d+),\d+\) and \((\d+),3\)",z["error"])
                assert sizes
                bridge["dimension_deficit"]=int(sizes.group(2))-int(sizes.group(1))
                bridge["dimension_equals_components_minus_one"]=(bridge["dimension_deficit"]==z["graph_components"]-1)
            graph.append(bridge)
    tabular("feasibility_verifier/backend_connectivity_witnesses.csv",graph)
    write("feasibility_verifier/runtime_and_backend.json",
          dict(timed_states=len(times), all_candidate_mean_ns=float(np.mean(times)),
               all_candidate_p95_ns=float(np.quantile(times,.95)), max_ns=int(max(times)),
               candidate_verdicts=dict(checked), max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               graph_disconnected=len(graph), graph_token_budget=dict(Counter(r["graph_necessary_status"] for r in graph)),
               graph_native=dict(Counter(r.get("native_witness","NOT_APPLICABLE") for r in graph)),
               dimension_deficit_matches_components_minus_one=sum(r.get("dimension_equals_components_minus_one",False) for r in graph),
               dimension_deficits=dict(Counter(r["dimension_deficit"] for r in graph if "dimension_deficit" in r)),
               elapsed_s=time.monotonic()-started))
    print(read(H/"feasibility_verifier/runtime_and_backend.json"),flush=True)


if __name__=="__main__":
    main()
