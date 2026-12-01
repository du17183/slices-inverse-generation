"""Cross-check actual C0/C2 GPU logits at the same generated prefix."""
import sys
import numpy as np

from core115 import *


def traces(path):
    with np.load(path,allow_pickle=False) as d:
        return {(r,int(p)):value for r,p,value in zip(d["request"],d["position"],d["logits"],strict=True)}


def main(stage):
    root=D/stage
    ref=P113/"data"/stage
    rc=read(root/"generation_receipt.json")
    current={r["request_id"]:r for r in read(root/"generated.json")}
    previous={r["request_id"]:r for r in read(ref/"generated.json") if r["method"]=="MLE"}
    result=[]
    cache=digests(P113)
    for row in rc["timings"]:
        seed=row["model"]["training_seed"]
        p=root/f"{seed}_C0_0000.npz"
        q=ref/f"{seed}_MLE_0000.npz"
        check(p,row["chunks"][0]["trace_sha256"])
        check(q,cache[str(q.relative_to(P113))])
        a,b=traces(p),traces(q)
        first=0
        bitwise=0
        rms=[]
        init_errors=[]
        same_top=True
        for (k,j),x in a.items():
            if (k,j) not in b:continue
            left,right=current[k],previous[k]
            assert left["prompt"]==right["prompt"]
            if left["token_ids"][:j]!=right["token_ids"][:j]:continue
            assert j>=len(left["prompt"])
            old=b[k,j]
            error=float(np.max(np.abs(x-old)))
            rms.append(error)
            if j==len(left["prompt"]):
                first+=1
                bitwise+=np.array_equal(x,old)
                init_errors.append(error)
                same_top &= x.argmax()==old.argmax()
        assert first==row["chunks"][0]["n"]==208 and max(rms)<=1e-4 and same_top
        result.append(dict(seed=seed,first_prefixes=first,first_logits_bitwise=int(bitwise),same_prefixes=len(rms),
            first_maxabs=max(init_errors),all_same_prefix_maxabs=max(rms),first_top1_equal=bool(same_top)))
    save(M/f"{stage}_cross_host_parity.json",dict(status="PASS",rows=result,tolerance=1e-4))
    print(stage,"C0 and archived C2 paired GPU logits",result,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
