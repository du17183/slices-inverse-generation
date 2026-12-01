"""Paired CPU timings on 64 frozen traces, full-token masks excluding shared EOS."""
from itertools import chain
from statistics import median
import sys,time

from inputs import ROOT,GRAMMAR,VOCAB,corpus,digest,write_csv,write_json
from prefix_parser import Parser
from safe_pruning import masks
from reserve_prefix import ReserveState
from prefix_state_machine import TokenSchema

samples=sorted(corpus(),key=lambda x:digest("cpu64:"+x[0]))[:64]
schema=TokenSchema(VOCAB)


def size(obj,seen):
    oid=id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    amount=sys.getsizeof(obj)
    if isinstance(obj,dict):
        return amount+sum(size(v,seen) for v in chain(obj.keys(),obj.values()))
    if isinstance(obj,(list,tuple,set)):
        return amount+sum(size(v,seen) for v in obj)
    return amount


def batch(arm,rep):
    rows=[]
    for ident,text,_ in samples:
        parser=Parser(GRAMMAR,None)
        native=ReserveState(schema) if arm=="native_M1" else None
        elapsed_check,elapsed_update=0,0
        healthy=True
        words=text.split()
        for i,w in enumerate(words):
            start=time.perf_counter_ns()
            options=native.allowed(415-i) if native else masks(parser,arm,check_eos=False)
            elapsed_check+=time.perf_counter_ns()-start
            if w not in options:
                healthy=False
                break
            start=time.perf_counter_ns()
            if native:
                native.accept(w)
            else:
                parser.append(w,known_legal=True)
            elapsed_update+=time.perf_counter_ns()-start
        state=native if native else parser.state
        data={k:v for k,v in vars(state).items() if k!="schema"}
        rows.append(dict(arm=arm,rep=rep,id=ident,tokens=i+1,all_content_accepted=healthy,
                         check_ns=elapsed_check,update_ns=elapsed_update,state_bytes=size(data,set())))
    return rows


trials=[]
arms=("A0","A1","A2","A3","native_M1")
for rep in range(6):
    order=arms[rep%len(arms):]+arms[:rep%len(arms)]
    for arm in order:
        trials.extend(batch(arm,rep))
    print(rep,flush=True)
write_csv(ROOT/"comparison/benchmark_per_sequence.csv",trials)
out={}
for arm in arms:
    rec=[r for r in trials if r["arm"]==arm]
    get=lambda k:sum(e[k] for e in rec)/sum(e["tokens"] for e in rec)
    round_rates=[sum(r["check_ns"]+r["update_ns"] for r in rec if r["rep"]==i)/
            sum(r["tokens"] for r in rec if r["rep"]==i)/1000 for i in range(6)]
    out[arm]={"check_us_per_token":get("check_ns")/1000,"update_us_per_token":get("update_ns")/1000,
        "avg_per_seq_ms":(sum(r["check_ns"]+r["update_ns"] for r in rec)/len(rec))/1e6,
        "avg_final_state_bytes":sum(r["state_bytes"] for r in rec)/len(rec),
        "per_round_total_us_per_token":round_rates,"median_total_us_per_token":median(round_rates),
        "sequences_not_admitted_native_scope":sum(not r["all_content_accepted"] for r in rec)}
write_json(ROOT/"comparison/benchmark_summary.json",out)
print(out)
