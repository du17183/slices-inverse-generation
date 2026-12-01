"""Verify the C0 full-support policy sign and sampler replay on CPU."""
import warnings
import torch
import numpy as np
from io34 import DATA,STOI,EOS,PLAN,dump,rngseed
from constraints import Grammar
from gen34 import decode
from grpo_math34 import token_lps
from model24 import load_m1

def main():
    torch.set_num_threads(4)
    m,ident=load_m1("eform",PLAN["model_seed"])
    m.eval()
    g=Grammar(STOI)
    rows=[dict(candidate_id=j,condition={"formation_energy_per_atom":-1.0},target_system="cubic") for j in range(2)]
    raw,logs,tape,metrics=decode(m,g,rows,rngseed("c0_fullsupport_crosscheck"),"C0",trunc=False,logps=True)
    x=[]
    for i,ids in enumerate(raw):
        n=ids.index(EOS)+1 if EOS in ids else len(ids)
        assert n==len(tape[i])
        x.append(dict(ids=ids[:n],target=-1.0,system="cubic"))
    with torch.no_grad():
        z,mask,_=token_lps(m,x,"cpu",.9)
    err=max(np.max(np.abs(z[i,:len(v)].numpy()-v)) for i,v in enumerate(tape))
    assert err<.0002
    dump(DATA/"grpo_policy_cpu.json",dict(passed=True,old_policy_max_abs_logp_err=float(err),
        rows=len(tape),tokens=sum(map(len,tape)),unchanged_sha=ident["sha256"]))
    print("On-policy rollout replay PASS",float(err),flush=True)
if __name__=="__main__":
    main()
