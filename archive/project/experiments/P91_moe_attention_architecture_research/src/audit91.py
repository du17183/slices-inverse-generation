"""Pin the read-only upstream files and confirm the actual module sizes and call graph."""
from pathlib import Path
from collections import Counter
import json

import torch

from common91 import ROOT,EXP,D,read,dump,sha
from models91 import build
from data45 import START, START_SHA

P90=EXP/"P90_beyond_mtp_transformer_component_search"

def main():
    paths=[
        "reports/P90_final_decision.md","reports/P90_experiment_summary.csv","reports/P90_equal_budget_results.md",
        "reports/P90_literature_catalog.md","manifests/P90_literature_catalog.json","manifests/P90_moe_nominal_flops.json",
        "src/models90.py","training/DenseExperts/step_1500.pt","training/DenseExperts/done.json",
        "manifests/base_architecture_audit.json",
    ]
    h={f:x for x,f in (line.split("  ",1) for line in (P90/"SHA256SUMS").read_text().splitlines())}
    parents=[]
    for name in paths:
        p=P90/name
        assert sha(p)==h[name],name
        parents.append(dict(path=str(p),sha256=h[name]))
    historical={"P90":parents}
    for p in EXP.iterdir():
        if p.name[:3] in ("P85","P86","P87","P88") and p.is_dir():
            n=p.name[:3]
            files=list((p/"reports").glob("*final_decision*"))
            base={"P85":"architecture85.py","P86":"architecture86.py","P87":"train87_impl.py","P88":"train88.py"}[n]
            files.append(p/"src"/base)
            historical[n]=[dict(path=str(x),sha256=sha(x)) for x in files]
    dump(D/"historical_identity.json",historical)
    from models90 import build as old
    x=old("DenseExperts")
    f=P90/"training/DenseExperts/step_1500.pt"
    ck=torch.load(f,weights_only=True,map_location="cpu")
    assert ck["arm"]=="DenseExperts" and ck["seed"]==9001 and ck["source_sha256"]==START_SHA
    x.load_state_dict(ck["model"],strict=True)
    x.eval()
    base=build("MLE")
    out={}
    torch.set_num_threads(2)
    from common91 import ARMS
    for arm in ARMS:
        m=x if arm=="DenseExperts" else (base if arm=="MLE" else build(arm))
        p=sum(q.numel() for q in m.parameters())
        active=m.base.active_parameters(p) if hasattr(m.base,"active_parameters") else p
        layers={}
        for i,branch in enumerate((m.base.blocks_1,m.base.blocks_2)):
            for j,layer in enumerate(branch):
                mod=m.base.adapters[i][j] if hasattr(m.base,"adapters") else None
                layers[f"{i}:{j}"]=dict(block=sum(t.numel() for t in layer.parameters()),additional=sum(t.numel() for t in mod.parameters()) if mod else 0)
        out[arm]=dict(parameters=p,active=active,layers=layers)
    model=x.base
    seen=Counter()
    hooks=[]
    def hook(name):
        def count(module,inp,out):
            seen[name]+=inp[0].shape[0]
        return count
    for branch in range(2):
        router=model.adapters[branch][7].router
        for i,e in enumerate(router.experts):
            hooks.append(e.register_forward_hook(hook(f"{branch}-{i}")))
    with torch.no_grad():
        n=6
        t=torch.arange(n).unsqueeze(0)
        model(t,prop=torch.tensor([[-1.0]]),sym=torch.eye(7)[[0]])
    for f in hooks:
        f.remove()
    assert len(seen)==8 and all(t==n+1 for t in seen.values())
    assert out["DenseExperts"]["parameters"]==out["SwitchMass"]["parameters"]==63972864
    assert out["DenseExperts"]["active"]-out["SwitchMass"]["active"]==2*3*2099712
    assert out["DenseExperts"]["parameters"]-out["DenseWide"]["parameters"]==7168
    assert not torch.cuda.is_initialized()
    dump(D/"P91_parameter_identities.json",dict(models=out,P90_dense_experts_forwards=seen,
              checkpoint_sha256=h["training/DenseExperts/step_1500.pt"],base_sha256=sha(START),full_context_use=7))
    print("P90 strict weight and expert calls PASS",out["DenseExperts"]["parameters"],dict(seen),flush=True)

if __name__=="__main__":
    main()
