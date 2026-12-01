"""Approximate Python-owned state bytes at every 16th and final frozen token."""
import sys
from itertools import chain
from statistics import mean
from inputs import ROOT,corpus,digest,GRAMMAR,VOCAB,write_json
from prefix_parser import Parser
from prefix_state_machine import TokenSchema
from reserve_prefix import ReserveState


def size(obj,seen):
    oid=id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj,dict):
        extras=chain(obj.keys(),obj.values())
    elif isinstance(obj,(list,tuple,set)):
        extras=iter(obj)
    else:
        extras=iter(())
    return sys.getsizeof(obj)+sum(size(v,seen) for v in extras)


schema=TokenSchema(VOCAB)
technical={"common_incremental":[], "native_M1":[]}
for ident,text,_ in sorted(corpus(),key=lambda x:digest("cpu64:"+x[0]))[:64]:
    st=Parser(GRAMMAR,None)
    native=ReserveState(schema)
    words=text.split()
    for i,w in enumerate(words,1):
        st.append(w,known_legal=True)
        native.accept(w)
        if i%16==0 or i==len(words):
            for key,val in (("common_incremental",st.state),("native_M1",native)):
                d={k:v for k,v in vars(val).items() if k!="schema"}
                technical[key].append(size(d,set()))
write_json(ROOT/"comparison/memory_summary.json",
           {k:{"prefix_snapshots":len(vals),"mean_bytes":mean(vals),"max_bytes":max(vals)}
           for k,vals in technical.items()})
