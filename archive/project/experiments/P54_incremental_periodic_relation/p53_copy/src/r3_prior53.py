"""Test whether R3 can be explained by the frozen corpus terminal-graph selection."""
from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score, r2_score
from common53 import DATA, REPORT, dump, readlines
from graph53 import basis_rank, forest_cycles

def main():
    refs={g["group"]:g for g in readlines(DATA/"graphs_and_witnesses.jsonl.gz") if g["status"]=="CANONICAL_PROBE"}
    labels={r["key"]:r for r in readlines(DATA/"future_relation_targets.jsonl.gz")}
    rows={"train":[],"val":[]}
    for r in readlines(DATA/"prefix_state_manifest.jsonl.gz"):
        c=refs[r["group"]]
        if r["event"]!=8 or r["view"]!=c["view"]:
            continue
        k=basis_rank(forest_cycles(len(r["symbols"]),r["committed"]))
        end=basis_rank(forest_cycles(len(c["elements"]),c["edges"]))
        m=labels[r["key"]]["final_components"]
        rows[r["split"]].append((r["components"],m,k,end))
    end_mode=Counter(r[1] for r in rows["train"]).most_common(1)[0][0]
    rank_mode=Counter(r[3] for r in rows["train"]).most_common(1)[0][0]
    Z,C,K,R=np.asarray(rows["val"]).T
    exact=(K<rank_mode)==(R>K)
    result=dict(train_components=dict(Counter(r[1] for r in rows["train"])),
         val_components=dict(Counter(map(int,C))),train_ranks=dict(Counter(r[3] for r in rows["train"])),
         val_ranks=dict(Counter(map(int,R))),prior_merge_R2=float(r2_score(Z-C,np.maximum(Z-end_mode,0))),
         prior_rank_AP=float(average_precision_score(R>K,K<rank_mode)),prior_rank_exact=int(exact.sum()),
         val_n=len(Z),scope="descriptive heuristic prior using only terminal mode in training")
    dump(DATA/"r3_terminal_prior.json",result)
    path=REPORT/"P53_cpu_probe_results.md"
    tag="## R3 的终态先验"
    old=path.read_text().split(tag)[0].rstrip()
    body=f"""\n\n{tag}\n\n第 8 条边的验证组终态商图连通分量分布为 {result['val_components']}，周期秩分布为 {result['val_ranks']}。只记住训练集的终态分量众数 {end_mode} 与周期秩众数 {rank_mode}，再用当前分量数和当前秩做差，即得合并数 R²={result['prior_merge_R2']:.4f}、秩增 AP={result['prior_rank_AP']:.4f}。因此探针在这些标签上的极高表现可由数据筛选出的终态先验解释，不能作为独立联合预测收益。此事后对照不改变 R2 预注册门。\n\n[终态先验回执](../data/r3_terminal_prior.json)\n"""
    path.write_text(old+body)
    print(result)

if __name__=="__main__":
    main()
