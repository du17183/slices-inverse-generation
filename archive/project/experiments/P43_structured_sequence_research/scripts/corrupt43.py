"""Paired equal-token corruption without changing the frozen vocabulary."""
from collections import defaultdict
from time import monotonic

from common43 import *
from event43 import EOS,read_events,serialized,G,VOCAB

METHODS=("D1","D2","D3","D4","D5")
PARTS=("B_external_train","B_external_validation","B_overlap_A_train","A_val")


def trace_path(split):
    return PROC/"corrupted_sequences"/f"{split}.jsonl.gz"


def span_lists(positions):
    out=[]
    for i in sorted(positions):
        if out and out[-1][1]==i:out[-1][1]=i+1
        else:out.append([i,i+1])
    return out


def pick(row, method):
    ids=row["ids"]
    events=row["events"]
    work=[q for q in events if q[1] in {"NODE","EDGE"}]
    nodes=[q for q in work if q[1]=="NODE"]
    edges=[q for q in work if q[1]=="EDGE"]
    start=work[0][2]
    end=len(ids)-1
    rng=np.random.default_rng(seed("corruption",row["group"],method))
    budget=max(1,min(len(edges),int(round(.15*(len(ids)-2)/3))))*3
    picks=[]
    anchor=None
    if method=="D1":
        positions=sorted(rng.choice(np.arange(start,end),size=budget,replace=False).tolist())
    elif method=="D2":
        left=int(rng.integers(start,end-budget+1))
        positions=list(range(left,left+budget))
    elif method=="D4":
        prefix={ev[2]:k for k,ev in enumerate(work)}
        ends={ev[3]:k+1 for k,ev in enumerate(work)}
        opts=[(prefix[left],ends[left+budget]) for left in prefix if left+budget in ends]
        assert opts
        left,right=opts[int(rng.integers(len(opts)))]
        picks=work[left:right]
        positions=[i for q in picks for i in range(q[2],q[3])]
    elif method in ("D3","D5"):
        all_ids=list(range(len(edges)))
        if method=="D5":
            anchor=int(rng.integers(len(nodes)))
            rr=[i for i,e in enumerate(edges) if anchor in e[5][:2]]
            rg=[i for i in all_ids if i not in set(rr)]
            order=[*rng.permutation(rr).tolist(),*rng.permutation(rg).tolist()]
        else:order=rng.permutation(all_ids).tolist()
        picks0=[]
        if budget>=6 and len(nodes)>=3 and rng.random()<.3:
            if anchor is None: choose=rng.choice(len(nodes),replace=False,size=3)
            else: choose=[anchor,*rng.choice([u for u in range(len(nodes)) if u!=anchor],replace=False,size=2)]
            picks0=[nodes[j] for j in choose]
        picks=picks0+[edges[k] for k in order[:(budget-len(picks0))//3]]
        positions=sorted(i for q in picks for i in range(q[2],q[3]))
    else:raise ValueError(method)
    mask=set(positions)
    assert len(positions)==len(mask)==budget and 0 not in mask and len(ids)-1 not in mask
    act=Counter()
    full_edges=[]
    hidden_nodes=set()
    hidden_incidences=0
    partial_fields=Counter()
    for q in work:
        spos=set(range(q[2],q[3]))
        hit=spos&mask
        if not hit: continue
        if len(hit)<len(spos):
            act["PARTIAL_"+q[1]]+=1
            if q[1]=="EDGE":
                for f,i in zip(("U","V","period"),range(q[2],q[3]),strict=True):
                    if i in hit:partial_fields[f]+=1
        else:
            act["FULL_"+q[1]]+=1
            if q[1]=="EDGE":full_edges.append(q)
            if q[1]=="NODE":hidden_nodes.add(q[5][0])
    linkage=sum(anchor in e[5][:2] for e in full_edges) if anchor is not None else 0
    leftover=sum(any(x in hidden_nodes for x in q[5][:2]) and not set(range(q[2],q[3])).issubset(mask) for q in edges)
    # External positional descriptors contain only holes, never original token identities.
    span=span_lists(positions)
    ans=[ids[k] for k in positions]
    seen=[(j,t) for j,t in enumerate(ids) if j not in mask]
    recovered=dict(seen)
    recovered.update(zip(positions,ans,strict=True))
    assert [recovered[i] for i in range(len(ids))]==ids
    pair_ambiguity=any(q[4]!=full_edges[0][4] for q in full_edges[1:])
    return dict(method=method,positions=positions,targets=ans,span_bounds=span,source_visible=len(ids)-budget,
        prefix_lm_input=len(ids)-1,target_count=budget,complete_edges=len(full_edges),
        complete_nodes=act["FULL_NODE"],partial_edges=act["PARTIAL_EDGE"],partial_fields=partial_fields,
        graph_dependencies_visible_to_hidden_nodes=leftover,
        two_edge_reorder_witness=pair_ambiguity,anchor=anchor,anchor_edges=linkage,
        edge_spans=[[q[2],q[3]] for q in full_edges])


def ambiguity(row, rec):
    ids=row["ids"]; mask=set(rec["positions"])
    # Swapping different complete edge records proves lexical ambiguity with identical multigraph.
    found=None
    edges=[q for q in row["events"] if q[1]=="EDGE" and set(range(q[2],q[3])).issubset(mask)]
    for a,b in zip(edges,edges[1:]):
        if a[4]!=b[4]:
            alter=ids.copy()
            alter[a[2]:a[3]],alter[b[2]:b[3]]=b[4],a[4]
            r=read_events(alter)
            assert serialized(r)==alter
            found="SAME_GRAPH_DIFFERENT_ORDER"
            break
    if found:return found
    # Short, fully logged native legality witness. Distinct graph chemistry is not claimed.
    for e in row["events"]:
        if e[1]!="EDGE":continue
        pos=e[3]-1
        if pos not in mask:continue
        altered=ids.copy()
        for tok in sorted(G.labels):
            if tok==VOCAB[ids[pos]]:continue
            altered[pos]=G.stoi[tok]
            try:
                read_events(altered)
                native=G.native(" ".join(VOCAB[i] for i in altered[1:-1]))
            except (ValueError,IndexError,ArithmeticError,RuntimeError,KeyError,TypeError):
                continue
            if native: return "ALTERNATIVE_PERIOD_LABEL_NATIVE_PASS"
        break
    return "NO_WITNESS_IN_BOUNDED_CHECK"


def main():
    start=monotonic(); summary={}; rows=[]; witness=[]
    validate_ids={r["group"] for r in sorted(stream(splitpath("B_external_validation")),key=lambda r:seed("witness",r["group"]))[:64]}
    for split in PARTS:
        cs={r:Counter() for r in METHODS}
        with gzip.open(trace_path(split),"wt",encoding="utf-8") as out:
            for row in stream(splitpath(split)):
                all_=[pick(row,m) for m in METHODS]
                assert len({m["target_count"] for m in all_})==1
                emit(out,dict(group=row["group"],split=split,original_token_count=len(row["ids"])-1,arms=all_))
                for v in all_:
                    m=v["method"]
                    cnt=cs[m]
                    cnt["n"]+=1
                    cnt["identity_recovered"]+=1
                    for k in ("target_count","source_visible","prefix_lm_input","complete_edges","complete_nodes","partial_edges",
                              "graph_dependencies_visible_to_hidden_nodes","two_edge_reorder_witness","anchor_edges"):
                        cnt[k]+=v[k]
                    cnt["edge_covered_group"]+=bool(v["complete_edges"])
                    cnt["node_covered_group"]+=bool(v["complete_nodes"])
                    cnt["end_near"]+=any(i>=len(row["ids"])-7 for i in v["positions"])
                    cnt["multiple_holes"]+=len(v["span_bounds"])>1
                    for k,n in v["partial_fields"].items():cnt["partial_"+k]+=n
                    if split=="B_external_validation" and row["group"] in validate_ids:
                        wit=ambiguity(row,v)
                        witness.append(dict(group=row["group"],method=m,result=wit))
                rows.append(dict(group=row["group"],split=split,hidden_positions=all_[0]["target_count"],
                     loss_target_d1_d5=all_[0]["target_count"],seq_tokens=len(row["ids"])-1,
                     output=str(trace_path(split).relative_to(HERE)),modes="|".join(METHODS),state="PASS"))
        summary[split]=cs
        print(split,{m:(x["n"],x["target_count"],x["partial_edges"]) for m,x in cs.items()},flush=True)
    tab(M/"corruption_manifest.csv",rows)
    tab(PROC/"roundtrip_results/ambiguity_witnesses.csv",witness)
    amb={m:Counter(r["result"] for r in witness if r["method"]==m) for m in METHODS}
    write(M/"corruption_summary.json",dict(splits=summary,bounded_ambiguity=amb,witness_groups=len(validate_ids),seconds=monotonic()-start))


if __name__=="__main__":main()
