"""Test whether algebraic size terms explain the predeclared EOS increment."""
import numpy as np

from common import DESIGN,HERE,ROOT,lines,load,write
from eos_analysis import bootstrap_errors,features,train_predict


def main():
    rows=list(lines(ROOT/"experiments/P21_condition_curriculum/data/graph_features.jsonl"))
    train=np.array([r["split"]=="train" for r in rows])
    val=~train
    x,groups,node,cols=features(rows,train)
    n=node.astype(float)
    length=np.array([r["length"] for r in rows],dtype=float)
    e=np.array([r["features"]["prefix100_edges"] for r in rows],dtype=float)
    # These terms are fully recoverable from sizes, without observing any prefix graph.
    extra=np.column_stack((2*e/n,e-n,n*e,n*length,length*e,length-n-3*e))
    base=np.c_[x["E2"],extra]
    graph=x["E3"][:,x["E2"].shape[1]:]
    duplicates={"mean_degree","mean_legal_endpoint_count","q90_legal_endpoint_count"}
    all_extra=[i for i,k in enumerate(cols) if k not in duplicates]
    closure=[i for i,k in enumerate(cols) if k.startswith("prefix") or k=="mean_uncovered_on_second"]
    matrices={"base":base,"graph":np.c_[base,graph[:,all_extra]],"closure_only":np.c_[base,graph[:,closure]]}
    per={}
    for s in DESIGN["seeds"]:
        targets={r["group"]:r["eos_nll"] for r in load(HERE/f"data/eos_groups_seed{s}.json")["groups"]}
        y=np.array([targets[g] for g in groups])
        estimates={}
        errors={}
        for arm,a in matrices.items():
            pred,_,stats=train_predict(a,y,train,val,groups)
            estimates[arm]=stats
            errors[arm]=y[val]-pred
        per[s]=(estimates,errors)
    contrasts={}
    base_err=np.stack([r["base"] for _,r in per.values()])
    for arm in ("graph","closure_only"):
        extension=np.stack([r[arm] for _,r in per.values()])
        contrasts[arm]=bootstrap_errors((base_err**2).mean(0),(extension**2).mean(0),
                                        np.abs(base_err).mean(0),np.abs(extension).mean(0))
        contrasts[arm]["per_seed"]={str(s):float(1-(extension[i]**2).sum()/(base_err[i]**2).sum())
                                    for i,s in enumerate(per)}
    write("data/eos_count_interaction_sensitivity.json",dict(exploratory=True,contrast=contrasts,
        basis_extra=["2E/N","E-N","N*E","N*L","L*E","L-N-3E"],
        excluded_from_graph=sorted(duplicates),metrics={str(s):r for s,(r,_) in per.items()}))
    print(contrasts,flush=True)


if __name__=="__main__":
    main()
