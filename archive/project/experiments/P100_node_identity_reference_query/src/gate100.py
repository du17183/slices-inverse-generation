"""Blind dev-only diagnostic prior to fitting any pointer."""
import socket
import time

from metrics100 import *
assert socket.gethostname()=="compute-2"
assert read(M/"split_receipt.json")["status"]=="PASS"
assert len(list(D.glob("*.npz")))==27
started=time.monotonic()
items=[]
sensitivity=[]
for seed in SEEDS:
    primary=None
    for arm in ARMS:
        a=archive(seed,arm,"dev")
        if primary is None:
            primary=a
        else:
            aligned(primary,a)
        v=cond_log(a,"vocab")
        vocab_ok=v.argmax(1)==a["gold"]
        for method,q in (("vocabulary",v),("fused",cond_log(a,"fused"))):
            for role,f in (("ALL",np.ones(len(v),bool)),("U",a["role"]==2),("V",a["role"]==3)):
                items.append(dict(seed=seed,arm=arm,method=method,role=role,**score(a,q,f)))
        if arm not in ("PRA","PRA-K2"):
            continue
        p=p_log(a)
        fused=native_gate_readout(a,p)
        assert np.allclose(np.exp(fused),np.exp(cond_log(a,"fused")),atol=2e-6,rtol=3e-5)
        ptr_ok=p.argmax(1)==a["gold"]
        for role,f in (("ALL",np.ones(len(v),bool)),("U",a["role"]==2),("V",a["role"]==3)):
            items.append(dict(seed=seed,arm=arm,method="pointer",role=role,**score(a,p,f),
                pointer_rescue=float((ptr_ok[f]&~vocab_ok[f]).mean()),
                vocab_rescue=float((~ptr_ok[f]&vocab_ok[f]).mean()),
                both_wrong=float((~ptr_ok[f]&~vocab_ok[f]).mean()),role_gate_mean=float((1/(1+np.exp(-a["gate"][f]))).mean())))
        for alpha in CFG["alpha_grid"]:
            sensitivity.append(dict(seed=seed,arm=arm,split="dev",variant="Original_PRA",alpha=alpha,**score(a,blend(v,p,alpha))))
p=[r for r in items if r["arm"]=="PRA" and r["method"]=="pointer" and r["role"]=="ALL"]
assert len(p)==3
signal=all(x["pointer_rescue"]>=.01 for x in p)
if not signal:
    for x in p:
        roles={r["role"]:r for r in items if (r["seed"],r["arm"],r["method"])==(x["seed"],"PRA","pointer")}
        assert set(roles)=={"ALL","U","V"}
    signal=all(next(r["top1"] for r in items if (r["seed"],r["arm"],r["method"],r["role"])==(s,"PRA","pointer","U")) >
               next(r["top1"] for r in items if (r["seed"],r["arm"],r["method"],r["role"])==(s,"PRA","pointer","V")) for s in SEEDS)
csvout(M/"development_gate_metrics.csv",items)
csvout(M/"development_original_alpha.csv",sensitivity)
dump(M/"mechanism_gate.json",dict(status="PASS" if signal else "STOP",tested_split="dev",sealed_test_read=False,
                                  fit_admission_reason="role retrieval deficit or pointer rescues >=1% all seeds",
                                  pointer_rescue=[x["pointer_rescue"] for x in p],cpu_wall_s=time.monotonic()-started))
print(read(M/"mechanism_gate.json"),flush=True)
