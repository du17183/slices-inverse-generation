"""Construct strict A/A and A/B pairs before loading any checkpoint."""
from collections import Counter,defaultdict
from functools import lru_cache
import gzip
import json
import numpy as np
from benchmark import p16
from semantic_prefix_aligner import scan
from p109io import *

def graph_state(snapshot):
    return snapshot.graph_key(),snapshot.legal

def selector_key(*args):
    return digest("1092026/"+"/".join(map(str,args)))

def stratum(row):
    pos=int(row["position"])
    return ("edge" if row["phase"]=="edge" else "partial",next(z for z in (63,127,255,414) if pos<=z))

def quotas(n,eligible):
    pools=defaultdict(list)
    for pid,opts in eligible.items():
        row=min(opts,key=lambda x:selector_key("choose",pid,*stratum(x),x["group_id"]))
        pools[stratum(row)].append(row)
    total=sum(map(len,pools.values()))
    raw={k:n*len(v)/total for k,v in pools.items()}
    counts={k:int(x) for k,x in raw.items()}
    for k in sorted(raw,key=lambda k:(counts[k]-raw[k],k))[:n-sum(counts.values())]:counts[k]+=1
    chosen=[]
    for k,v in sorted(pools.items()):
        chosen.extend(sorted(v,key=lambda x:selector_key("draw",x["structure_id"]))[:counts[k]])
    if len(chosen)!=n:raise ValueError(f"Pilot needs {n} eligible structures, found {total}")
    return chosen

def historical():
    h8=rows(P108/"manifests/P108_historical_manifest.csv")
    archived={r["path"]:r["sha256"] for r in h8}
    trusted=read(P108/"inference/scheduler_config.json")
    model_sha=trusted["service"]["checkpoint_sha256"]
    receipt=read(P38/"data/replay_receipt.json")
    assert receipt["status"]=="PASS"
    source=P38/"data/request_manifest.jsonl.gz"
    assert sha(source)==archived[str(source.relative_to(EXP.parent))]
    with gzip.open(source,"rt") as f:
        requests={x["sample_id"]:x for x in map(json.loads,f) if x["arm"]=="C2"}
    inspected=0
    p38_tape=[]
    p104_keys=set()
    p104_member=0
    for m in rows(P108/"manifests/P108_prefix_group_manifest.csv"):
        if m["panel"]=="P104" and m["type"]=="same_structure_equivalent":
            p104_member+=1
            p104_keys.add((m["prefix_sha256"],int(m["position"])))
    possible_positions=set()
    for r in receipt["batches"]:
        if r["arm"]!="C2":continue
        f=P38/r["path"]
        assert sha(f)==r["sha256"]
        with np.load(f,allow_pickle=False) as data:
            assert data["logits"].shape==(r["stored_positions"],183) and np.isfinite(data["logits"]).all()
            ids,offsets=data["token_ids"],data["offsets"]
            for lo,hi in zip(offsets[:-1],offsets[1:],strict=True):
                seq=bytes(int(i) for i in ids[lo:hi])
                possible_positions.update((digest(seq[:i].hex()),i) for i in range(len(seq)))
        inspected+=r["stored_positions"]
        p38_tape.append(dict(path=str(f),sha256=r["sha256"],vectors=r["stored_positions"]))
    assert inspected==62529
    by=Counter((r["weight_sha"],r["task"]) for r in requests.values())
    return dict(p104_pairs_group_count=5201,p104_group_members=p104_member,p104_present_full_logits=0,
         p38_vectors=inspected,p38_requests=len(requests),p38_blocks=len(p38_tape),
         p38_identity_counts=[dict(weight=k[0],task=k[1],requests=v) for k,v in sorted(by.items())],
         p38_same_weight_requests=sum(v for k,v in by.items() if k[0]==model_sha),
         p38_prefix_hash_position_intersection=len(possible_positions&p104_keys),
         p104_current_model_sha256=model_sha,strict_reusable_pairs=0,p38_files=p38_tape,
         constraint="An exact matching model, graph, prefix, condition, tokenizer and position must all hold.")

def main():
    protocol=check_protocol()
    if (M/"pair_lock.json").exists():raise ValueError("Pairs already sealed")
    h=historical()
    freeze=P104/"manifests"
    cfg=read(P108/"inference/scheduler_config.json")
    vocab_path=(P108/cfg["files"]["vocabulary"]).resolve()
    if sha(vocab_path)!=cfg["service"]["vocabulary_sha256"]:raise ValueError("Tokenizer identity")
    grammar=p16.p15.Grammar(read(vocab_path))
    ids_of=lambda s:tuple(grammar.stoi[v] for v in s.split())
    identity={r["structure_id"]:r for r in rows(freeze/"P104_structure_identity_manifest.csv")}
    admitted=defaultdict(dict)
    origins=defaultdict(set)
    for r in rows(freeze/"P104_equivalence_admission.csv"):
        if r["admission_status"] not in {"ELIGIBLE_TRAIN","ELIGIBLE_HELDOUT_ONLY"}:continue
        if r["level2_result"]!="CERTIFIED" or r["c2"]!="PASS" or r["type"]!="EDGE_EVENT_PERMUTATION":
            raise ValueError("Invalid edge certificate")
        ident=r["structure_id"]
        a,b=r["original_slices"],r["alternative_slices"]
        a_sha,b_sha=digest(a),digest(b)
        assert (a_sha,b_sha)==(r["original_sha256"],r["alternative_sha256"])
        atoms=len(json.loads(r["node_mapping"]))
        assert json.loads(r["node_mapping"])==list(range(atoms))
        assert r["split"]==identity[ident]["split"]
        for k,s in ((a_sha,a),(b_sha,b)):admitted[ident][k]=ids_of(s)
        origins[ident].add(a_sha)
    if any(len(v)!=1 for v in origins.values()):raise ValueError("Ambiguous canonical source")
    all_archived=rows(P108/"manifests/P108_prefix_group_manifest.csv")
    by=defaultdict(list)
    for a in all_archived:
        if a["panel"]=="P104" and a["type"]=="same_structure_equivalent":by[a["group_id"]].append(a)
    assert len(by)==5201
    @lru_cache(maxsize=60)
    def positions(ident,view):
        seq=admitted[ident][view]+(grammar.stoi["<"],)
        return {s.position:s for s in scan(grammar,seq)}
    pair_by=defaultdict(lambda:defaultdict(list))
    rejected=[]
    for gid,group in by.items():
        ident=group[0]["structure_id"]
        (orig,)=origins[ident]
        options=sorted(group,key=lambda r:selector_key("view",gid,r["view"]))
        a=next((r for r in group if r["view"]==orig),None)
        b=next((r for r in options if r["view"]!=orig),None)
        if a is None or b is None:
            rejected.append(dict(group_id=gid,reason="NO_CANONICAL_AT_THIS_STATE",structure_id=ident))
            continue
        assert all(a[k]==b[k] for k in ("position","condition","legal","phase","graph_sha256","material_id","structure_id"))
        i=int(a["position"])
        oa,ob=(positions(ident,r["view"])[i] for r in (a,b))
        assert graph_state(oa)==graph_state(ob)
        assert oa.graph_digest==a["graph_sha256"]==ob.graph_digest
        assert oa.history==a["prefix_sha256"] and ob.history==b["prefix_sha256"] and oa.history!=ob.history
        assert oa.legal==tuple(json.loads(a["legal"]))
        pa,pb=(admitted[ident][r["view"]][:i] for r in (a,b))
        assert pa!=pb and Counter(pa)==Counter(pb)
        assert Counter(admitted[ident][a["view"]])==Counter(admitted[ident][b["view"]])
        ins=identity[ident]
        assert ins["original_cif_sha256"] and ins["material_id"]==a["material_id"]
        if len(oa.legal)<2:
            rejected.append(dict(group_id=gid,reason="FORCED_SINGLETON",structure_id=ident))
            continue
        group_label=sorted([a["next_event"],b["next_event"]])
        info=dict(group_id=gid,structure_id=ident,material_id=ins["material_id"],split=a["split"],
             position=i,phase=a["phase"],nodes=len(oa.atoms),edges=sum(n for _,n in oa.edges),legal=list(oa.legal),
             checkpoint_sha256=h["p104_current_model_sha256"],structure_sha256=ins["original_cif_sha256"],
             graph_sha256=a["graph_sha256"],A=pa,B=pb,A_prefix_sha256=oa.history,B_prefix_sha256=ob.history,
             A_view_sha256=a["view"],B_view_sha256=b["view"],condition=json.loads(a["condition"]),
             teacher_event_match=group_label[0]==group_label[1])
        pair_by[a["split"]][ident].append(info)
    requested=defaultdict(set)
    for s,panel in pair_by.items():
        for groups in panel.values():
            for x in groups:requested[x["position"],x["phase"]].add(s)
    # Build negative candidates from canonical sequences with identical position and phase.
    negatives=defaultdict(list)
    for ident,vs in origins.items():
        (view,)=vs
        i=identity[ident]
        seq=admitted[ident][view]
        for snap in scan(grammar,seq+(grammar.stoi["<"],),
                         lambda pos,phase,n:(pos,phase) in requested):
            negatives[snap.position,snap.role].append((i,snap.graph_digest,seq[:snap.position],snap.history))
    def attach(row):
        def eligible(x):
            i,g,seq,_=x
            return (i["split"] in ({"test"} if row["split"]=="test" else {"train","val"}) and
                    i["structure_id"]!=row["structure_id"] and i["material_id"]!=row["material_id"] and
                    i["original_cif_sha256"]!=row["structure_sha256"] and g!=row["graph_sha256"] and
                    seq not in (row["A"],row["B"]))
        candidates=[x for x in negatives[row["position"],row["phase"]] if eligible(x)]
        if not candidates:return None
        i,g,seq,pref_sha=min(candidates,key=lambda x:(x[0]["crystal_system"]!=row["condition"][1],
                                   x[0]["split"]!=row["split"],selector_key("negative",row["group_id"],x[0]["structure_id"])))
        return row|dict(N=seq,N_structure_id=i["structure_id"],N_structure_sha256=i["original_cif_sha256"],
               N_graph_sha256=g,N_prefix_sha256=pref_sha,N_same_system=i["crystal_system"]==row["condition"][1],
               N_native_system=i["crystal_system"],N_native_formation_energy=float(i["formation_energy_eV_per_atom"]))
    eligible=defaultdict(dict)
    for s,panel in pair_by.items():
        for ident,opts in panel.items():
            pairs=[]
            for r in opts:
                q=attach(r)
                if q is None:rejected.append(dict(group_id=r["group_id"],reason="NO_EXACT_POSITION_PHASE_NEGATIVE",structure_id=ident))
                else:pairs.append(q)
            if pairs:eligible[s][ident]=pairs
    pilot=quotas(128,eligible["train"])+quotas(128,eligible["val"])
    test=[min(v,key=lambda r:selector_key("test",k,*stratum(r),r["group_id"])) for k,v in sorted(eligible["test"].items())]
    assert len({r["structure_sha256"] for r in pilot+test})==len(pilot)+len(test)
    save(M/"pilot_pairs.json",pilot)
    save(M/"test_pairs.json",test)
    emit(M/"group_exclusions.csv",rejected)
    lock=dict(protocol=protocol,known_groups=len(by),rejected=dict(Counter(r["reason"] for r in rejected)),
              eligible_by_split={s:dict(groups=sum(map(len,v.values())),structures=len(v)) for s,v in eligible.items()},
              planned={k:dict(path=str(f"manifests/{k}_pairs.json"),sha256=sha(M/f"{k}_pairs.json"),count=len(panel))
                       for k,panel in (("pilot",pilot),("test",test))},manifest_inputs=[
                            dict(path=str(p),sha256=sha(p)) for p in (
                            freeze/"P104_structure_identity_manifest.csv",freeze/"P104_equivalence_admission.csv",
                            P108/"manifests/P108_prefix_group_manifest.csv",P108/"inference/scheduler_config.json",vocab_path)],
              checkpoint=cfg["service"],grouping="same full certified edge multiset, same observed state, literal differences in edge triple order")
    save(M/"historical.json",h)
    save(M/"pair_lock.json",lock)
    print(lock,flush=True)

if __name__=="__main__":main()
