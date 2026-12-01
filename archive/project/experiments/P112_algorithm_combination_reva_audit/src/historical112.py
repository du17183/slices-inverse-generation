"""Audit raw P93 records and recompute frozen crossed contrasts."""
from collections import Counter
import numpy as np
import report93 as hist
from core112 import *

def main():
    v=[]
    for n in SEEDS:
        v.append(hist.selected(n,"test"))
        for arm,cell in v[-1].items():
            part=P93/"runs"/str(n)
            buf=hist.arm_records(part,"test",cell["case"])
            assert len(buf)==500 and sum(r["reasonable"] for r in buf)/5==cell["reasonable"]
            assert cell["n"]==500
    weights={**hist.PLUS,"average K2 main":(-.5,.5,-.5,.5),"average PRA main":(-.5,-.5,.5,.5)}
    effects=[]
    for label,w in weights.items():
        for f in hist.FIELDS:
            effects.append(dict(contrast=label,metric=f,**hist.statistic(v,w,f)))
    emit(D/"P93_factorial_recompute.csv",effects)
    e=next(r for r in effects if r["contrast"]=="次要 · 交互" and r["metric"]=="alignn")
    assert abs(e["mean"]-0.13333333333333333)<1e-8,e
    z=[{k:r[k] for k in ("seed","arm","n","step","main_tokens","aux_tokens","update_cuda_s","clock_s","alignn","p0","reasonable","unique","novel","generation_wall_s")}
       for x in v for r in x.values()]
    emit(D/"P93_source_arm_results.csv",z)

    arch=read(P104/"data/admission.json")
    assert arch["historical_alt"]==6904 and arch["historical_groups"]==1734
    pp=[P111/"src/select111.py",P111/"src/metrics111.py",P111/"src/stats111.py",
        P104/"src/reva_training.py",P104/"src/equivalence_sampler.py",P93/"src/combination.py",
        P93/"src/train93.py",P93/"src/report93.py",E/"P92_structured_transformer_architecture/src/models92.py",
        E/"P45_advanced_sequence_architecture/src/mtp45.py",E/"P45_advanced_sequence_architecture/src/data45.py",
        E/"P46_mtp_k2_replication/src/arch46.py"]
    p=(M/"historical_sources.sha256")
    p.write_text("".join(f"{sha(x)}  {x}\n" for x in pp))
    print("P93 original 6000 rows re-read; crossed interaction reproduced; P104 legacy count checked",e,flush=True)
if __name__=="__main__":main()
