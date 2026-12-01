"""Recompute graph summaries from the pinned P18 parser, with observability receipts."""
from collections import Counter,defaultdict,deque
import gzip
import hashlib
import json
import math

import numpy as np

from common import DESIGN,HERE,ROOT,WINDOW,baseline,lines,load,records,vocab,write
from constraints import Grammar
from prefix_graph import PrefixGraph

G=Grammar(vocab())
IT=G.itos
SIGNS={"-":-1,"o":0,"+":1}
PHASES=("header","atoms","edge","second","image","ended","unknown")


def ratio(x,y):
    return x/y if y else 0.


def view(p,t):
    n=len(p.symbols)
    h=len(p.current_cov)
    missing=n-h
    pending=len(set(p.partial)-p.current_cov)
    moves={"second":2,"image":1}
    slots=int(p.phase=="second")
    b=p.lex.edge_bound(missing-pending,slots,moves.get(p.phase,0))
    if p.phase=="atoms":
        b=max(b,3)
    if p.phase=="header":
        b=p.g.header_distance.get(p.lex.header,416)+4
    if p.phase=="unknown":
        b=416
    eligible=p.lex.allowed(WINDOW-t,2) if p.phase in ("atoms","edge","second") and n<=20 else ()
    data=dict(nodes=n,edges=len(p.lex.keys),covered=h,uncovered=missing,
              coverage=ratio(h,n),pending=len(p.partial),components=p.components,
              possible_endpoints=sum(w in G.indices for w in eligible),
              lower_bound=b,remaining_slack=WINDOW-t-b,ready=int(p.c2_eos),
              repeated_edges=p.lex.duplicates,translated_axes=int(np.count_nonzero(p.axis_counts)))
    data.update({"phase_"+z:int(p.phase==z) for z in PHASES})
    return data


def full_graph(p):
    n=len(p.symbols)
    links=defaultdict(set)
    voltages=defaultdict(list)
    for u,v,pair in sorted(p.lex.keys):
        links[u].add(v)
        links[v].add(u)
        q=np.array([SIGNS[i] for i in pair],dtype=np.int64)
        voltages[u].append((v,q))
        voltages[v].append((u,-q))
    diam=0
    for i in range(n):
        seen={i:0}
        queue=deque([i])
        while queue:
            u=queue.popleft()
            for j in links[u]-seen.keys():
                seen[j]=seen[u]+1
                queue.append(j)
        diam=max(diam,max(seen.values()))
    potentials={}
    cycles=[]
    for i in range(n):
        if i in potentials:
            continue
        potentials[i]=np.zeros(3,dtype=np.int64)
        queue=deque([i])
        while queue:
            u=queue.popleft()
            for j,q in voltages[u]:
                if j not in potentials:
                    potentials[j]=potentials[u]+q
                    queue.append(j)
                else:
                    cycles.append(potentials[u]+q-potentials[j])
    rank=int(np.linalg.matrix_rank(np.asarray(cycles))) if cycles else 0
    d=p.degree[:n]
    d_freq=np.asarray(list(Counter(d).values()))
    d_freq=d_freq/max(1,len(d))
    entropy=float(-np.sum(d_freq*np.log(d_freq)))
    edges=len(p.lex.keys)
    pairs=len({(u,v) for u,v,_ in p.lex.keys})
    return dict(max_degree=int(d.max()) if len(d) else 0,mean_degree=float(d.mean()) if len(d) else 0.,
        degree_variance=float(d.var()) if len(d) else 0.,degree_entropy=entropy,edges_per_node=ratio(edges,n),
        edge_duplicates=ratio(p.lex.duplicates,len(p.edges)),endpoint_pairs=pairs,
        periodic_labels=len({pair for _,_,pair in p.lex.keys}),
        periodic_edge_fraction=ratio(sum(pair!="ooo" for _,_,pair in p.lex.keys),edges),
        connected_components=p.components,diameter_max_component=diam,cycle_betti=edges-n+p.components,
        pair_density=ratio(pairs,n*(n+1)/2),periodic_cycle_rank=rank)


def oracle_rows(markers):
    directory=ROOT/"experiments/P18_graph_attention_cpu/data/shards"
    for file in sorted(directory.glob("*/prefix_labels.jsonl.gz")):
        with gzip.open(file,"rt") as f:
            for line in f:
                row=json.loads(line)
                group=row["group"]
                if group in markers and row["consumed"] in markers[group]:
                    yield (group,row["consumed"]),row


def training_features():
    rows=records()
    required={}
    for g,row in rows.items():
        n=len(row["words"])
        required[g]={math.floor(n*f) for f in (.25,.50,.75,1.)}
    oracle=dict(oracle_rows(required))
    assert len(oracle)==sum(map(len,required.values()))
    with (HERE/"data/graph_features.jsonl").open("x") as output:
        for g,r in rows.items():
            words=r["words"]
            n=len(words)
            p=PrefixGraph(G,distances=False)
            p.feed(">")
            features={}
            ambiguity=[]
            near_uncovered=[]
            for t,token in enumerate([*words,"<"]):
                if t in required[g]:
                    features[t]=view(p,t)
                    v=oracle[g,t]
                    assert (len(p.symbols),len(p.edges),len(p.current_cov),p.components)==(
                        v["nodes"],v["edges"],v["n_covered"],v["components"])
                    features[t].update(native_eos=v["native_eos"],
                                       logged_edges_to_eos=v["edges_to_first_legal"],
                                       logged_tokens_to_eos=v["tokens_to_first_legal"])
                if token in G.indices and p.phase in ("atoms","edge","second"):
                    n_allowed=sum(k in G.indices for k in p.lex.allowed(WINDOW-t,2))
                    assert n_allowed
                    ambiguity.append(n_allowed)
                    if p.phase=="second":
                        near_uncovered.append(len(p.symbols)-len(p.current_cov))
                if t<n:
                    p.feed(token)
            final=full_graph(p)
            final.update(mean_legal_endpoint_count=float(np.mean(ambiguity)),
                         q90_legal_endpoint_count=float(np.quantile(ambiguity,.9)),
                         mean_uncovered_on_second=float(np.mean(near_uncovered)))
            assert int(p.c2_eos)
            for frac in (.25,.50,.75,1.):
                final.update({f"prefix{int(frac*100)}_{k}":v for k,v in
                              features[math.floor(n*frac)].items()})
            obj=dict(group=g,split=r["split"],length=n,n_atoms=len(p.symbols),n_elements=len(set(p.symbols)),
                     system=r["system"],features=final)
            output.write(json.dumps(obj,allow_nan=False)+"\n")
    print(f"PASS: {len(rows)} groups and {len(oracle)} frozen prefix reference positions",flush=True)


def historical_candidates():
    p15=ROOT/"p15_20261122"
    p16=ROOT/"experiments/P16_constraint_validation"
    ledger={}
    for row in lines(p15/"data/P15_sample_ledger.jsonl"):
        key=(row["run"],row["request"])
        assert key not in ledger
        ledger[key]=row
    assert len(ledger)==900
    src=sorted((ROOT/"experiments").glob("baseline_*"))
    for fold in src:
        _,task,rs=fold.name.split("_")
        seed=int(rs[4:])
        weights=load(fold/"provenance.json")["weight_sha256"]
        for row in load(fold/"evaluation/outcomes.json"):
            synced=ledger.pop((fold.name,row["candidate_id"]))
            assert synced["rng_seed"]==row["rng_seed"] and synced["token_ids"]==row["token_ids"]
            yield "P14",fold.name,None,task,seed,"C0",weights,row,["P15 ledger replay"],synced["first_graph_reject_line"]
    assert not ledger
    for block in load(p15/"configs/pilot.json")["blocks"]:
        run=block["run"]
        _,task,rs=run.split("_")
        seed=int(rs[4:])
        weights=load(baseline(task,seed)/"provenance.json")["weight_sha256"]
        for arm in ("E0","E1","E2","E3","E4","C1","C2","C3"):
            for row in load(p15/f"runs/{run}/{arm}/evaluation/outcomes.json"):
                assert row["rng_seed"]==block["rng"]
                yield "P15",run,None,task,seed,"C0" if arm=="E0" else arm,weights,row,[],None
    for b in load(p16/"configs/design.json")["blocks"]:
        task,seed=b["task"],b["train_seed"]
        weights=load(baseline(task,seed)/"provenance.json")["weight_sha256"]
        for arm in ("C0","C1","N1","N2","C2","C3"):
            for row in load(p16/f"runs/{b['id']}/{arm}/evaluation/outcomes.json"):
                assert (row["arm"],row["rng_seed"],row["checkpoint_sha"])==(arm,b["rng"],weights)
                yield "P16",b["run"],b,task,seed,arm,weights,row,[],None


def failure(row,p,eos):
    if row["reasonable"]:
        return "REASONABLE"
    n=len(p.symbols)
    if n>20:
        return "ABOVE_NODE_CAP"
    if n and n!=len(p.current_cov) and p.phase!="unknown":
        if eos is not None:
            return "EARLY_EOS_UNCOVERED"
        return "UNCOVERED_NO_EOS"
    if row.get("dead_step") is not None:
        return "CONSTRAINT_DEAD_END"
    if not row["syntax_valid"] or not row["parse_ok"] or p.phase=="unknown":
        return "OTHER_PARSE"
    if not row["native_graph_ok"]:
        return "OTHER_NATIVE_GRAPH"
    if not row["full_reconstruction"]:
        return "RECONSTRUCTION_FAIL"
    return "GEOMETRY_FAIL"


def historical_features():
    hashes={}
    count=Counter()
    alias=0
    repeated_text=defaultdict(set)
    prefixsteps=set(DESIGN["graph"]["historical_steps"])
    with (HERE/"data/history_features.jsonl").open("x") as f:
        for stage,run,block,task,seed,arm,weights,row,aliases,prior_status in historical_candidates():
            tokens=row["token_ids"]
            assert all(x in IT for x in tokens)
            i=row["candidate_id"]
            req_pos=row.get("index_in_batch",None)
            if req_pos is None:
                req_pos=i-block["template_offset"] if block else i
            rng=row["rng_seed"]
            spec=dict(condition=row["condition"],system=row["target_system"])
            slot=(weights,rng,req_pos,json.dumps(spec,sort_keys=True))
            token_sha=hashlib.sha256(bytes(tokens)).hexdigest()
            key=(*slot,arm)
            if key in hashes:
                assert hashes[key]==token_sha
                count["dedup"]+=1
                continue
            hashes[key]=token_sha
            alias+=len(aliases)
            repeated_text[token_sha].add(slot)
            n=tokens.index(G.stoi["<"]) if G.stoi["<"] in tokens else len(tokens)
            stop=min(n,row["dead_step"]) if row.get("dead_step") is not None else n
            eos=n if n<len(tokens) and stop==n else None
            w=[IT[i] for i in tokens[:stop]]
            event=PrefixGraph(G,distances=False)
            event.feed(">")
            observations={}
            for t,token in enumerate(w,1):
                event.feed(token)
                if t in prefixsteps and t<stop:
                    observations[t]=view(event,t)
            status=failure(row,event,eos)
            count[stage+":"+arm]+=1
            obj=dict(stage=stage,run=run,task=task,train_seed=seed,arm=arm,
                     group=f"{weights}:{rng}",position=req_pos,request=i,checkpoint=weights,
                     token_sha=token_sha,labels=spec,final_length=stop,reasonable=row["reasonable"],
                     classification=status,end_nodes=len(event.symbols),end_uncovered=len(event.symbols)-len(event.current_cov),
                     first_eos=eos,archived_first_reject=prior_status,observations=observations,aliases=aliases)
            f.write(json.dumps(obj,allow_nan=False)+"\n")
    write("data/history_reconciliation.json",dict(tally=dict(count),p15_audit_rows_linked_to_p14=alias,
          text_hash_cross_request_collisions=sum(len(slots)>1 for slots in repeated_text.values())))
    print("PASS: frozen request reconciliation",dict(count),flush=True)


if __name__=="__main__":
    training_features()
    historical_features()
