"""Stratify FP16 quantization coalescence by true first-occurrence distance."""
import csv
from collections import defaultdict

import numpy as np

from common52 import DATA, P51, REPORT, digest, load

def main():
    all_rows=[]
    source=load(DATA/"frozen_inputs.json")["targets"]
    prior=dict((n,h) for h,n in (line.split("  ",1) for line in (P51/"SHA256SUMS").read_text().splitlines()))
    for split in ("A_train","A_val"):
        path=DATA/f"targets_{split}.npz"
        assert digest(path)==source[split]["sha256"]
        d=np.load(path,allow_pickle=False)["d"]
        a,b=np.nonzero(d>=0)
        finite=np.zeros((len(d),int(d.max())+1),dtype=bool)
        finite[a,d[a,b]]=True
        choices=defaultdict(list)
        for i,x in enumerate((4096-np.arange(finite.shape[1])).astype(np.float16)):
            choices[float(x)].append(i)
        colliding=np.zeros(finite.shape[1],dtype=np.int64)
        for pair in choices.values():
            if len(pair)>1:
                m=finite[:,pair]
                colliding[pair]=(m & (m.sum(1,keepdims=True)>1)).sum(0)
        count=finite.sum(0)
        filename=f"data/TOP_{split}_first_distance.csv"
        assert digest(P51/filename)==prior[filename]
        with (P51/filename).open() as f:
            for z in csv.DictReader(f):
                i=int(z["first_distance"])
                assert count[i]==int(z["candidates"])
                assert colliding[i]==int(z["any_finite_tie"])
        for i,(n,k) in enumerate(zip(count,colliding,strict=True)):
            if n:
                all_rows.append(dict(split=split,first_distance=i,finite_candidates=int(n),fp16_coalesced=int(k),
                  fp16_coalesced_fraction=float(k/n),fp32_coalesced=0))
    with (DATA/"ties_by_exact_first_distance.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    lines=["","## 按首次出现距离分层","","每行以该距离段的全部有限候选为分母。并列指该候选与同一位置另一个不同真距离落在同一分值，不限于首分。FP32 并列数均为 0。各精确距离由 P52 整数快照独立重算并与 P51 封存计数一致。","",
           "|分割|距离段|有限项|FP16 合并项|比例|","|---|---:|---:|---:|---:|"]
    for s in ("A_train","A_val"):
        for lo,hi in ((0,0),(1,1),(2,5),(6,15),(16,31),(32,63),(64,127),(128,255),(256,4095)):
            bucket=[r for r in all_rows if r["split"]==s and lo<=r["first_distance"]<=hi]
            n=sum(r["finite_candidates"] for r in bucket)
            k=sum(r["fp16_coalesced"] for r in bucket)
            if n:
                lines.append(f"|{s}|{lo}–{hi}|{n:,}|{k:,}|{k/n:.2%}|")
    lines+=["","[逐距离并列 CSV](../data/ties_by_exact_first_distance.csv) · [CPU 排序评价测试](../data/rank_metric_tests.json)"]
    path=REPORT/"P52_precision_correctness.md"
    appendix="\n".join(lines)+"\n"
    doc=path.read_text().split("\n## 按首次出现距离分层")[0].rstrip()
    path.write_text(doc+"\n"+appendix)
    print(len(all_rows),"split/distance rows checked",flush=True)

if __name__=="__main__":
    main()
