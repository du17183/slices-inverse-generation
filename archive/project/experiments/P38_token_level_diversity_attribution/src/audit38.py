"""CPU provenance, requirement-row joins, and graph-event reconstruction."""
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path
import os

import numpy as np

from core38 import (A,ARMS,BLOCKS,COMPONENTS,DATA,EOS,EXP,HERE,N,P16,PLAN,ROOT,STOI,VOCAB,
                    WINDOW,csv_out,digest,dump,read,seed_for,write_lines)
from constraints import Grammar
from mask30 import Masks,Prefix
from prefix_graph import PrefixGraph
from readout28 import decode_completion

G=Grammar(STOI)


def components(s,t):
    """Masks with full intersection exactly equal to C2 at a reachable lexical prefix."""
    g=s.g
    rem=WINDOW-t
    n=s.n
    missing=n-len(s.covered)
    result={name:set(VOCAB) for name in COMPONENTS}
    phase=s.phase
    lexical={"<"}
    if phase=="header":
        lexical.update(g.header_children[s.header])
        if s.header in g.headers:
            lexical.update(g.elements)
        result["edge_budget"].difference_update(w for w in g.header_children[s.header]
                                                 if 1+g.header_distance[s.header+w]+4>rem)
        if rem<4 and s.header in g.headers:
            result["edge_budget"].difference_update(g.elements)
    if phase=="atoms":
        lexical.update(g.elements)
        if n>=len(g.indices):
            result["node_cap"].difference_update(g.elements)
        if 1+s.edge_bound(missing+1)>rem:
            result["cover_budget"].difference_update(g.elements)
    if phase in ("atoms","edge","second"):
        lexical.update(g.indices)
        result["references"].difference_update(w for w,i in g.indices.items() if i>=n)
        if phase=="second":
            if rem<2:
                result["edge_budget"].difference_update(g.indices)
            result["cover_budget"].difference_update(w for w,i in g.indices.items()
                if 1+s.edge_bound(missing-len({s.u,i}-s.covered),0,1)>rem)
        else:
            if rem<3:
                result["edge_budget"].difference_update(g.indices)
            result["cover_budget"].difference_update(w for w,i in g.indices.items()
                if 1+s.edge_bound(missing-(i not in s.covered),1,2)>rem)
    if phase=="image":
        lexical.update(g.labels)
        result["cover_budget"].difference_update(g.labels if
            1+s.edge_bound(missing-len({s.u,s.v}-s.covered))>rem else ())
    if phase!="edge":
        result["EOS_phase"].discard("<")
    if missing:
        result["cover_budget"].discard("<")
    result["lexical"]=lexical
    return result


def event_before(s):
    return {"header":"Header","atoms":"Node","edge":"U","second":"V","image":"Periodic",
            "unknown":"Unknown"}[s.phase]


def event_rows(row,verify_serials,verified):
    scan=PrefixGraph(G,distances=False)
    fast=Prefix(G)
    masks=Masks(G)
    end=row["first_eos"]
    upto=WINDOW if end is None else end+1
    source=row["token_ids"]
    no_lexical_poison=True
    prefix_consistent=True
    for t,i in enumerate(source[:upto]):
        word=VOCAB[i]
        s=scan.lex
        phase=s.phase
        primary=event_before(s)
        legal=masks.allowed_ids(fast,WINDOW-t)
        if prefix_consistent:
            base=tuple(sorted(STOI[x] for x in s.allowed(WINDOW-t,2)))
            assert tuple(sorted(legal))==base,(row["sample_id"],t,legal,base)
        else:
            assert not legal
        one=components(s,t) if phase!="unknown" and prefix_consistent else None
        component_ids=None
        if one is not None:
            assert tuple(sorted(STOI[w] for w in set.intersection(*one.values())))==tuple(sorted(legal)),(row["sample_id"],t)
            component_ids=[[STOI[w] for w in sorted(x)] for x in one.values()]
        cov=tuple(sorted(s.covered))
        phase_verified=False
        if (row["sample_id"],t) in verify_serials:
            fresh=PrefixGraph(G,distances=False)
            for x in source[:t]:
                fresh.feed(VOCAB[x])
            assert fresh.snapshot()==scan.snapshot()
            assert fast.phase==s.phase and fast.n==s.n and fast.covered==s.covered and fast.keys==s.keys
            verified[phase]+=1
            phase_verified=True
        refs=list(scan.partial)
        eos_legal=EOS in legal
        state=dict(phase=phase,header=s.header,n=s.n,edge_count=len(scan.edges),coverage=len(cov),
                   covered=cov,components=scan.components,partial=refs,eos_legal=eos_legal,
                   references=dict(addressable=len(G.indices),declared_addressable=min(s.n,len(G.indices)),
                                   committed=sorted(scan.lex.covered),pending=refs),
                   declared_species=scan.symbols.copy())
        role=scan.feed(word)
        if fast.phase not in ("unknown","ended"):
            fast.append(word)
        assert (fast.phase,fast.n,fast.covered,fast.u,fast.v,fast.keys)==(s.phase,s.n,s.covered,s.u,s.v,s.keys)
        assert row["arm"]!="C2" or i in legal or (i==EOS and row["dead_step"]==t)
        event_kind={"AtomNode":"Node","EndpointU":"U","EndpointV":"V","PeriodicEdgeLabel":"Periodic",
                    "EOS":"EOS","EOS_INCOMPLETE":"EOS","SymmetryHeader":"Header"}.get(role.role,"Other")
        yield dict(sample_id=row["sample_id"],position=t,token_id=i,token_role=event_kind,
                   parser_event=role.role,decision_class=primary,
                   event_span=[t-2,t] if role.role=="PeriodicEdgeLabel" else [t,t],
                   commits_edge=role.role=="PeriodicEdgeLabel",prefix_length=t,sequence_length=upto,
                   state=state,legal=list(sorted(legal)),components=component_ids,validated=phase_verified,
                   past_c2_violation=not no_lexical_poison)
        no_lexical_poison &= i in legal
        if s.phase=="unknown":
            prefix_consistent=False
    if scan.phase=="edge" or scan.phase=="ended":
        if row["parse_ok"]:
            G.parser.from_SLICES(row["slices"],strategy=4,fix_duplicate_edge=False)
            assert G.parser.atom_symbols==scan.symbols
            assert np.array_equal(G.parser.edge_indices,np.array([x[:2] for x in scan.edges]))
            assert np.array_equal(G.parser.to_jimages,np.array([[{"-":-1,"o":0,"+":1}[w] for w in x[2]] for x in scan.edges]))
            verified["complete_native"]+=1


def main():
    records={}
    locks={}
    archive={str((A/p.removeprefix("./")).resolve()):value for value,p in
             [l.strip().split(maxsplit=1) for l in (A/"SHA256SUMS").read_text().splitlines()]}
    catalog=[]
    counts=[]
    primary={}
    for arm in ARMS:
        target=A/"runs"/arm/"outcomes.json"
        assert digest(target)==archive[str(target)]
        out={r["sample_id"]:r for r in read(target)}
        assert len(out)==300
        for block,b in BLOCKS.items():
            folder=ROOT/"experiments"/b["run"]
            if b["run"] not in locks:
                prov=read(folder/"provenance.json")
                w=digest(folder/"baseline.pt")
                assert prov["weight_sha256"]==w
                t=read(folder/"vocab.json")
                assert t["stoi"]==STOI and N==183
                cfg=read(folder/"config.yaml")
                assert cfg["params"]["block_size"]==WINDOW==415
                locks[b["run"]]=dict(checkpoint=str(folder/"baseline.pt"),sha256=w,task=b["task"],
                    train_seed=b["train_seed"],provenance=prov,model_params=cfg["params"],
                    config_sha=digest(folder/"config.yaml"),vocab_sha=digest(folder/"vocab.json"),
                    condition_keys=list(b["requests"][0]["condition"]),groups=[])
            path=A/"runs"/arm/block/"raw.json"
            assert archive[str(path)]==digest(path)
            items=read(path)
            assert len(items)==len(b["requests"])
            aligned=[]
            for raw,request in zip(items,b["requests"],strict=True):
                r=out.pop(raw["sample_id"])
                aligned.append(r)
                assert all(r.get(k)==v for k,v in raw.items() if k not in ("syntax_valid",))
                assert all(r[k]==request[k] for k in ("candidate_id","condition","target_system"))
                assert r["weight_sha"]==locks[b["run"]]["sha256"]
                body,end,status=decode_completion(r["token_ids"])
                exact=(body or "",end,status)==(r["slices"],r["first_eos"],r["readout_status"])
                assert exact,(r["sample_id"],status,r["readout_status"])
                catalog.append({k:r.get(k) for k in ("arm","sample_id","task","train_seed","block","candidate_id","rng_seed",
                    "target_system","first_eos","syntax_valid","parse_ok","native_graph_ok","full_reconstruction","reasonable",
                    "status","weight_sha","evidence_dir","structure_json")} | dict(condition=r["condition"],
                    checkpoint_id=b["run"],source_file=str(path.relative_to(ROOT)),
                    p28_readout_match=exact,generated_positions=end+1 if end is not None else WINDOW))
            if arm in ("C0","C2"):
                records[arm,block]=aligned
        assert not out
        rr=[r for r in catalog if r["arm"]==arm]
        counts.append(dict(arm=arm,requests=len(rr),**{f:sum(r[f] for r in rr) for f in
            ("syntax_valid","parse_ok","native_graph_ok","full_reconstruction","reasonable")},
            failures=Counter(r["status"] for r in rr),mean_tokens=float(np.mean([r["generated_positions"] for r in rr])),
            mean_first_eos=float(np.mean([r["first_eos"] for r in rr if r["first_eos"] is not None]))))
    slots=defaultdict(list)
    for (arm,block),rr in records.items():
        for r in rr:
            e=r["first_eos"]
            slots[arm,block].extend((r["sample_id"],i) for i in range(e+1 if e is not None else WINDOW))
    verified=Counter()
    drawn=set()
    rng=np.random.default_rng(seed_for("sample_audit"))
    for pool in slots.values():
        drawn.update(pool[i] for i in rng.choice(len(pool),12,replace=False))
    total=Counter()
    for (arm,block),rr in records.items():
        path=DATA/"events"/arm/f"{block}.jsonl.gz"
        def all_events():
            for r in rr:
                for record in event_rows(r,drawn,verified):
                    total[arm]+=1
                    yield record
        write_lines(path,all_events())
    frozen=[ROOT/"p15_20261122/src/constraints.py",ROOT/"p15_20261122/src/infer.py",
            ROOT/"experiments/P18_graph_attention_cpu/src/prefix_graph.py",ROOT/"experiments/P17_cross_attention/src/kv.py",
            ROOT/"experiments/P28_fudge_mbr/src/readout28.py",ROOT/"experiments/P30_constrained_curriculum/src/mask30.py",
            P16/"configs/design.json",ROOT/"repositories/SLICES-v4.0.2/src/slices/core.py"]
    for lock in locks.values():
        lock.pop("groups")
    dump(DATA/"historical_lock.json",dict(checkpoints=locks,frozen_sources={str(f.relative_to(ROOT)):digest(f) for f in frozen},
        sampler=dict(T=PLAN["t"],top_k=PLAN["k"],top_p=PLAN["p"],vocab=N,window=WINDOW)))
    dump(DATA/"historical_receipt.json",dict(counts=counts,events=total,verified_positions=len(drawn),
        verified_detail=verified,p28_disagreements=0))
    write_lines(DATA/"request_manifest.jsonl.gz",catalog)
    print("CPU historical PASS",dict(total),len(drawn),dict(verified),flush=True)


if __name__=="__main__":
    main()
