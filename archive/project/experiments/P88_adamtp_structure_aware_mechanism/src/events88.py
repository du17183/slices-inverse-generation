"""Map the frozen tokenizer's atoms and edge triplets to loss-only event metadata."""
from itertools import accumulate
import csv
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from audit_alex import split_graph
from data45 import BOS, EOS, VOCAB
from common88 import CFG, ROLES, ROOT, uid, dump, sha

ROLE = {n:i for i,n in enumerate(ROLES)}
D = ROOT / "manifests"
WIDTH = 415

def parse(ids):
    if ids[0] != BOS or ids[-1] != EOS or len(ids) > WIDTH + 1 or any(x in (BOS, EOS) for x in ids[1:-1]):
        raise ValueError("Boundary, EOS or maximum length failed")
    words = [VOCAB[x] for x in ids[1:-1]]
    nodes, edges, header = split_graph(" ".join(words))
    headers = len(header.split())
    count = len(nodes)
    pos = 0
    events = []
    for name, width, values in (("HEADER", headers, (header,)),):
        if width:
            events.append((name,pos,pos+width,list(values)))
            pos += width
    for k in range(count):
        events.append(("NODE", pos, pos+1, [words[pos]]))
        pos += 1
    for edge in edges:
        if (str(edge[0]),str(edge[1])) != tuple(words[pos:pos+2]):
            raise ValueError("Parser and tokenizer endpoint disagreement")
        direction = ''.join("-o+"[v+1] for v in edge[2:])
        if direction != words[pos+2]:
            raise ValueError("Parser and tokenizer translation disagreement")
        events.append(("EDGE",pos,pos+3,[int(edge[0]),int(edge[1]),*edge[2:]]))
        pos += 3
    if pos != len(words):
        raise ValueError("Events do not account for all input tokens")
    events.append(("EOS",pos,pos+1,[EOS]))
    roles = []
    mapping = []
    for i, (kind,left,right,_) in enumerate(events):
        if left != len(roles):
            raise ValueError("Event spans are not contiguous")
        names = ("U","V","PERIOD") if kind == "EDGE" else (kind,)*(right-left)
        roles.extend(ROLE[name] for name in names)
        mapping.extend([i]*(right-left))
    if len(roles) != len(ids)-1:
        raise ValueError("Role length disagrees with tokenizer")
    return roles, mapping, events

def causal_states(ids, events):
    """State at prediction anchor t uses x[:t+1], including BOS."""
    length=len(ids)-1
    entries={i:(kind,left,values) for kind,left,right,values in events for i in range(left,right)}
    score=np.zeros(length,dtype=np.float32)
    states=np.zeros((length,5),dtype=np.int16)
    n=edge_count=axis=isolated=partial=0
    degree=np.zeros(20,dtype=np.int16)
    for t in range(length):
        if t:
            kind,left,values=entries[t-1]
            if kind=="NODE":
                n+=1
                isolated+=1
            elif kind=="EDGE":
                partial=t-left
                if partial==3:
                    a,b,*period=values
                    for endpoint in (a,b):
                        assert endpoint<n
                        isolated-=int(degree[endpoint]==0)
                        degree[endpoint]+=1
                    for k,v in enumerate(period):
                        if v:
                            axis|=1<<k
                    edge_count+=1
                    partial=0
        states[t]=(n,edge_count,axis,isolated,partial)
        score[t]=((3-axis.bit_count())/3 + (isolated/n if n else 0.) + (partial!=0))/3
    return score, states

def parquet(path, table):
    temp=path.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(table),temp,compression="zstd")
    temp.replace(path)

def build(rows):
    start=time.monotonic()
    n=len(rows)
    roles=np.full((n,WIDTH),-1,np.int8)
    event_map=np.full((n,WIDTH),-1,np.int16)
    scores=np.full((n,WIDTH),np.nan,np.float32)
    idx=np.asarray([len(r["ids"])-1 for r in rows],dtype=np.int16)
    valid=np.zeros(n,bool)
    raw=[]
    e_table=[]
    unknown=[]
    sample=set(sorted(range(n),key=lambda i:uid("events",rows[i]["group"]))[:250])
    checks=[]
    for i,r in enumerate(rows):
        try:
            role, group, events = parse(r["ids"])
            if role != r["roles"]:
                raise ValueError("Role disagreement with frozen D20000")
            score, observed = causal_states(r["ids"],events)
        except (ValueError,StopIteration,KeyError,IndexError,AssertionError) as e:
            role=[ROLE["UNKNOWN_ROLE"]]*int(idx[i])
            group=[-1]*int(idx[i])
            unknown.append(dict(row=i,id=r["group"],reason=repr(e)))
            score=np.full(idx[i],np.nan,np.float32)
            events=[]
        else:
            valid[i]=True
        roles[i,:idx[i]]=role
        event_map[i,:idx[i]]=group
        scores[i,:idx[i]]=score
        raw.append(dict(row=i,group=r["group"],target_ids=r["ids"][1:],role_ids=role,event_ids=group,
                       original_token_length=len(r["ids"]),padding_to_model_window=int(WIDTH-idx[i]),
                       bos_id=r["ids"][0],eos_id=r["ids"][-1],window=WIDTH,truncated=False,parse_status="PASS" if valid[i] else "UNKNOWN_ROLE"))
        e_table.append(dict(row=i,group=r["group"],events=[
            dict(id=j,kind=kind,start=left,stop_exclusive=right,
                 u=value[0] if kind=="EDGE" else None,v=value[1] if kind=="EDGE" else None,
                 tx=value[2] if kind=="EDGE" else None,ty=value[3] if kind=="EDGE" else None,tz=value[4] if kind=="EDGE" else None)
            for j,(kind,left,right,value) in enumerate(events)]))
        if i in sample:
            words=[VOCAB[x] for x in r["ids"]]
            checks.append(dict(row=i,group=r["group"],human_readable=" ".join(words),
                               token_map=" ".join(f"{t}:{VOCAB[j]}[{ROLES[role[t]]};{group[t]}]" for t,j in enumerate(r["ids"][1:])),
                               nodes=sum(e[0]=="NODE" for e in events),edges=sum(e[0]=="EDGE" for e in events),
                               eos_position=int(idx[i]-1),padding_in_window=int(WIDTH-idx[i]),status="PASS" if valid[i] else "UNKNOWN_ROLE"))
    parquet(D/"P88_token_role_manifest.parquet",raw)
    parquet(D/"P88_structural_event_manifest.parquet",e_table)
    with (D/"P88_human_readable_event_audit.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=tuple(checks[0]))
        w.writeheader()
        w.writerows(checks)
    np.savez_compressed(D/"P88_event_arrays.npz",roles=roles,event_ids=event_map,prefix_scores=scores,lengths=idx,valid=valid)
    available={str(s):{name:int((roles[:,s-1:]==code).sum()) for code,name in enumerate(ROLES)} for s in (2,3)}
    dump(D/"P88_fixed_coverage_quotas.json",dict(roles=ROLES,available_D20000_by_actual_target=available,
         policy="integer equal counts over capped structural roles; treat HEADER as overflow only",
         overflow_priority=CFG["balanced_priority"],strict_equal_counts_per_span=True,shared_by=["FixedCoverage","StructureAware"]))
    dump(D/"P88_event_audit.json",dict(rows=n,parsed=int(valid.sum()),unknown=unknown,human_readable=len(checks),
         min_len=int(idx.min()),max_len=int(idx.max()),rechecked_against_frozen_roles=True,wall_s=time.monotonic()-start))
    return roles,event_map,scores,idx,valid
