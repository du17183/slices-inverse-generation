"""Check whether stored pre-decision C2 state is associated with remaining length."""
from collections import defaultdict
from common107 import *
from request_state_manager import Request, WINDOW
from mask30 import Prefix
from infer import Grammar
from scipy.stats import spearmanr
import numpy as np

def main():
    g=Grammar(read(stage(100)/"manifests/vocabulary.json"))
    by=defaultdict(list)
    points={32,64,128,256,384}
    for p in sorted((stage(104)/"generated").glob("*" + "/block_*.json")):
        for row in read(p)["records"]:
            first=row["first_eos"]
            limit=WINDOW if first is None else first+1
            pref=Prefix(g)
            state=Request(row,pref)
            for pos,tok in enumerate(row["token_ids"][:limit]):
                if pos in points:
                    need,eos,phase=state.closure()
                    by[pos].append(dict(need=need,eos=int(eos),phase=phase,slack=max(0,WINDOW-pos-need),
                        residual=limit-pos,censored=first is None,case=p.parent.name))
                state.generated.append(tok)
                pref.append(g.itos[tok])
    result=[]
    for step,items in sorted(by.items()):
        groups=["all",*sorted({x["case"] for x in items})]
        for case in groups:
            chosen=[x for x in items if case=="all" or x["case"]==case]
            uncensored=[x for x in chosen if not x["censored"]]
            def numeric(k):
                if len({x[k] for x in uncensored})<2:return None
                return float(spearmanr([x[k] for x in uncensored],[x["residual"] for x in uncensored]).statistic)
            b=[x["residual"] for x in uncensored if x["eos"]]
            a=[x["residual"] for x in uncensored if not x["eos"]]
            result.append(dict(prefix_position=step,scope=case,n=len(chosen),token_limit_censored=len(chosen)-len(uncensored),
                closure_vs_remaining_spearman=numeric("need"),eos_eligible_n=len(b),
                eos_eligible_median_remaining=float(np.median(b)) if b else None,
                eos_ineligible_n=len(a),eos_ineligible_median_remaining=float(np.median(a)) if a else None,
                boundary="Archive association at fixed positions; temporal/survival selection; online scheduler cannot see EOS"))
    emit(REPORT/"P107_c2_state_signal.csv",result)

if __name__=="__main__":
    main()

