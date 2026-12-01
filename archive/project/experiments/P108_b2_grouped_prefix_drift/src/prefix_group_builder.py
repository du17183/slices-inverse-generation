"""Build auditable groups from text and compute only supported archived contrasts."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import gzip
import json
import numpy as np

from common108 import *
from semantic_prefix_aligner import scan,energy_context
from prefix_drift_metrics import measure,group_dispersion
from infer import Grammar

P104=stage(104)
G=Grammar(read(stage(100)/"manifests/vocabulary.json"))
EOS,BOS=G.stoi["<"],G.stoi[">"]
ANCHORS={16,32,64,128,256}
FIELDS=("panel","type","split","group_id","structure_id","material_id","view","condition","checkpoint_sha256","position","nodes",
        "edges","phase","graph_sha256","prefix_sha256","legal","next_token","next_event","alignment","logits","source","offset")

@dataclass
class Member:
    frame: object
    row: dict
    z: object=None

TRACK={}
@lru_cache(maxsize=None)
def archive(n,rel):
    try:p,v=sealed(n,rel)
    except (KeyError, FileNotFoundError):
        p=stage(n)/rel
        v=sha(p)
        verified="OBSERVED_ONLY_NO_SEAL_ENTRY"
    else:verified="MATCH"
    TRACK[str(p)]=(v,verified)
    return p

def condition_of(row):
    return energy_context({"formation_energy_per_atom":float(row["formation_energy_eV_per_atom"])},row["crystal_system"])

def tokenize(t):
    out=[G.stoi[q] for q in t.split()]
    if not out or any(q in {BOS,EOS} for q in out):raise ValueError("Unexpected serialized sequence")
    return out+[EOS]

def clipped(ids):
    if ids and ids[0]==BOS:ids=ids[1:]
    if EOS not in ids:raise ValueError("Teacher sequence lacks EOS")
    return ids[:ids.index(EOS)+1]

def row_member(s,identity,material,view,context,source,ids,*,checkpoint="",offset=None,z=None):
    i=s.position
    if ids[i]==EOS:event=(EOS,)
    else:
        step={"edge":3,"atoms":1,"second":2,"image":1,"header":1}.get(s.role,1)
        event=tuple(ids[i:i+step])
    return Member(s,dict(structure_id=identity,material_id=material,view=view,condition=context,checkpoint_sha256=checkpoint,
        position=i,nodes=len(s.atoms),edges=sum(n for _,n in s.edges),phase=s.role,graph_sha256=s.graph_digest,
        prefix_sha256=s.history,legal=s.legal,next_token=ids[i],next_event=event,alignment="identity_allowed_by_key",
        logits="ARCHIVED_RAW" if z is not None else "NOT AVAILABLE",source=source,offset=offset),z)

def distinct(members):
    past=set()
    out=[]
    for r in sorted(members,key=lambda q:(q.row["structure_id"],q.row["view"],q.frame.position)):
        if r.frame.history in past:continue
        past.add(r.frame.history)
        out.append(r)
    return out

def add(groups,key,m):
    groups[key].append(m)

def strict_group_key(m):
    return m.frame.graph_key(),m.frame.legal

def collect_equivalents():
    id_path=archive(104,"manifests/P104_structure_identity_manifest.csv")
    admission_path=archive(104,"manifests/P104_equivalence_admission.csv")
    base={r["structure_id"]:r for r in rows(id_path)}
    texts=defaultdict(dict)
    for r in rows(admission_path):
        if r["admission_status"] not in {"ELIGIBLE_TRAIN","ELIGIBLE_HELDOUT_ONLY"}:continue
        assert r["level2_result"]=="CERTIFIED" and r["c2"]=="PASS" and r["type"]=="EDGE_EVENT_PERMUTATION"
        identity=r["structure_id"]
        label=base[identity]
        assert r["split"]==label["split"] and r["material_id"]==label["material_id"]
        mapping=json.loads(r["node_mapping"])
        assert mapping==list(range(len(mapping)))
        for k in ("original","alternative"):
            text=r[k+"_slices"]
            h=digest(text)
            assert h==r[k+"_sha256"]
            texts[identity][h]=text
    exposure=Counter()
    result={}
    for sid,views in texts.items():
        row=base[sid]
        split=row["split"]
        context=condition_of(row)
        buckets=defaultdict(list)
        exposure[split]+=1
        for name,t in sorted(views.items()):
            ids=tokenize(t)
            for s in scan(G,ids,lambda pos,role,n:role in ("edge","image","second") and n>=2):
                m=row_member(s,sid,row["material_id"],name,context,str(admission_path.relative_to(PROJECT)),ids)
                add(buckets,strict_group_key(m),m)
        for key,values in buckets.items():
            involved=distinct(values)
            if len(involved)<2:continue
            result["P104","same_structure_equivalent",split,(sid,key)]=involved
            subtype="same_complete_event_state" if values[0].frame.role=="edge" else "same_live_event_state"
            result["P104",subtype,split,(sid,key)]=involved
    split_audit=[]
    for identity,row in sorted(base.items()):
        if row["split"]!="train" or identity in texts:
            split_audit.append(dict(structure_id=identity,material_id=row["material_id"],split=row["split"],
                c=row["formation_energy_eV_per_atom"],system=row["crystal_system"],
                original_cif_sha256=row["original_cif_sha256"],views=len(texts.get(identity,{})),
                group_policy="frozen P104 E2 edge-order only"))
    emit(M/"P108_data_split_manifest.csv",split_audit)
    view_splits=defaultdict(set)
    for sid,views in texts.items():
        for h in views:view_splits[h].add(base[sid]["split"])
    crossover=sum(len(x)>1 for x in view_splits.values())
    assert crossover==0
    return result,base,exposure,len(view_splits),crossover

def collect_d20000(base):
    data=archive(81,"manifests/D20000_rows.json")
    universe=read(data)
    assert len(universe)==20000
    g=defaultdict(list)
    rejected=Counter()
    snapshots=0
    for r in universe:
        sid=r["group"]
        label=base[sid]
        assert label["split"]=="train"
        assert float(r["energy"])==float(label["formation_energy_eV_per_atom"])
        ids=clipped(r["ids"])
        context=condition_of(label)
        if not ids:continue
        seen=set()
        try:
            for s in scan(G,ids,lambda pos,role,n:role=="edge" and n in {2,4,8}):
                if len(s.edges)==0:continue
                m=row_member(s,sid,label["material_id"],"canonical",context,str(data.relative_to(PROJECT)),ids)
                key=(context,strict_group_key(m))
                if key not in seen:
                    add(g,key,m)
                    snapshots+=1
                    seen.add(key)
        except ValueError as exc:
            rejected[str(exc)]+=1
    out={}
    same_prefix=0
    for key,gp in g.items():
        if len({m.row["structure_id"] for m in gp})<2:continue
        versions=distinct(gp)
        if len(versions)<2:
            same_prefix+=1
            continue
        out["D20000","same_partial_graph","train",key]=versions
    return out,dict(anchors=snapshots,exact_condition_groups=len(g),identical_prefix_collision_groups=same_prefix,
                    rejected=sum(rejected.values()),rejection_sample=dict(rejected.most_common(12)))

def gzrows(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:return [json.loads(l) for l in f]

def collect_p38():
    receipt=read(archive(38,"data/replay_receipt.json"))
    assert receipt["status"]=="PASS"
    samples={r["sample_id"]:r for r in gzrows(archive(38,"data/request_manifest.jsonl.gz")) if r["arm"]=="C2"}
    chosen=[r for r in receipt["batches"] if r["arm"]=="C2"]
    assert len(samples)==300 and len(chosen)==27
    grouped={k:defaultdict(list) for k in ("same_partial_graph","same_property","same_local_semantics","same_property_different_stage")}
    facts=Counter()
    for rec in chosen:
        npath=archive(38,rec["path"])
        assert sha(npath)==rec["sha256"]
        block=rec["block"]
        ep=archive(38,f"data/events/C2/{block}.jsonl.gz")
        events=gzrows(ep)
        with np.load(npath,allow_pickle=False) as f:
            z,legal,ids,offsets=(f[key] for key in ("logits","legal","token_ids","offsets"))
            assert z.shape==legal.shape==(len(events),183) and np.isfinite(z).all()
            assert len(ids)==len(events)==offsets[-1]==rec["stored_positions"]
            facts["vectors"]+=len(ids)
            for lo,hi in zip(offsets[:-1],offsets[1:],strict=True):
                ids_i=[int(i) for i in ids[lo:hi]]
                records=events[lo:hi]
                identity=records[0]["sample_id"]
                info=samples[identity]
                context=energy_context(info["condition"],info["target_system"])
                weight=info["weight_sha"]
                facts["requests"]+=1
                assert info["generated_positions"]==hi-lo
                for s in scan(G,ids_i,lambda pos,role,n:n>=2 or pos in ANCHORS,require_legal=False):
                    a=s.position
                    e=records[a]
                    assert e["sample_id"]==identity and e["position"]==a and e["token_id"]==ids_i[a]
                    assert tuple(e["legal"])==s.legal==tuple(np.flatnonzero(legal[lo+a]))
                    facts["mask_rechecked"]+=1
                    if not s.legal:
                        facts["excluded_empty_support"]+=1
                        continue
                    assert ids_i[a] in s.legal
                    m=row_member(s,identity,"","rollout",context,str(npath.relative_to(PROJECT)),ids_i,checkpoint=weight,
                                 offset=int(lo+a),z=z[lo+a].copy())
                    root=(info["task"],info["train_seed"],weight,context)
                    if m.row["edges"]>=2 and s.role in ("edge","image","second"):
                        add(grouped["same_partial_graph"],(root,strict_group_key(m)),m)
                    if a in ANCHORS:
                        add(grouped["same_property"],root,m)
                        add(grouped["same_property_different_stage"],root,m)
                        local=(s.role,len(s.atoms),s.pending,tuple(s.atoms[i] for i in s.pending))
                        add(grouped["same_local_semantics"],(root,a,local),m)
    result={}
    separate=Counter()
    for kind,d in grouped.items():
        for key,items in d.items():
            z=distinct(items)
            if len({r.row["structure_id"] for r in z})<2:continue
            if kind=="same_property_different_stage" and len({r.frame.role for r in z})<2:continue
            if kind=="same_partial_graph":separate["strict_groups_after_dedup"]+=1
            result["P38",kind,"archived_rollout",key]=z
    separate.update(facts)
    return result,dict(separate)

def quant(xs):
    if not xs:return dict(mean=None,median=None,p95=None)
    return dict(mean=float(np.mean(xs)),median=float(np.median(xs)),p95=float(np.quantile(xs,.95)))

def group_outputs(groups):
    members,details,dispersion=[],[],[]
    stats=defaultdict(list)
    for key,group in groups.items():
        panel,kind,split,_=key
        gid=digest(stable(key))[:24]
        stage_key=key[:3]
        verified=kind in ("same_structure_equivalent","same_complete_event_state","same_live_event_state","same_partial_graph")
        strict_allowed=kind in {"same_structure_equivalent","same_complete_event_state","same_live_event_state"} or kind=="same_partial_graph"
        for a in group:
            members.append(dict(panel=panel,type=kind,split=split,group_id=gid,**a.row))
        grp=pd=dict(panel=panel,type=kind,split=split,group_id=gid,n=len(group),
                 structures=len({r.row["structure_id"] for r in group}) if panel!="P38" else None,
                 requests=len({r.row["structure_id"] for r in group}) if panel=="P38" else None,views=len({r.row["view"] for r in group}),
                 min_len=min(r.frame.position for r in group),max_len=max(r.frame.position for r in group),
                 nodes_min=min(r.row["nodes"] for r in group),nodes_max=max(r.row["nodes"] for r in group),
                 edges_min=min(r.row["edges"] for r in group),edges_max=max(r.row["edges"] for r in group),
                 support_min=min(len(r.frame.legal) for r in group),support_max=max(len(r.frame.legal) for r in group),
                 supports_count=len({r.frame.legal for r in group}),graph_states=len({r.row["graph_sha256"] for r in group}),
                 label_token_variants=len({r.row["next_token"] for r in group}),
                 next_event_variants=len({r.row["next_event"] for r in group}),strict=verified)
        stats[stage_key].append(grp)
        if group[0].z is None:
            dispersion.append(grp|dict(group_mean_kl=None,status="NOT AVAILABLE: full prefix logits not archived"))
            continue
        supported=verified and grp["supports_count"]==1
        gd=group_dispersion([r.z for r in group],group[0].frame.legal) if supported else None
        dispersion.append(grp|dict(group_mean_kl=gd,status="MEASURED_ALIGNED" if supported else "DIAGNOSTIC_ONLY_WEAK_GROUP"))
        if supported:
            pairs=list(combinations(group,2))
        else:
            # Select fixed anchors by metadata only. Reuse and weights are explicit.
            # Form at most 24 distinct request pairs in this weak diagnostic.
            ordered=sorted(group,key=lambda r:digest(r.row["structure_id"]+"/"+str(r.frame.position)))
            pairs=[]
            used=set()
            for aa,bb in combinations(ordered,2):
                rid=tuple(sorted((aa.row["structure_id"],bb.row["structure_id"])))
                if rid[0]==rid[1] or rid in used:continue
                if kind=="same_property_different_stage" and aa.frame.role==bb.frame.role:continue
                pairs.append((aa,bb))
                used.add(rid)
                if len(pairs)==24:break
        for a,b in pairs:
            x=measure(a.z,b.z,a.frame.legal,b.frame.legal,a.row["next_token"],b.row["next_token"])
            if not strict_allowed:
                for k in ("aligned_js","aligned_tv","aligned_kl_i_to_j","rank_spearman","matched_event_nll_delta","top1_same","both_sampled_correct"):x[k]=None
                x["support_status"]="LEXICAL_DIAGNOSTIC_ONLY"
            details.append(dict(panel=panel,type=kind,split=split,group_id=gid,left=a.row["structure_id"],right=b.row["structure_id"],
                left_source=a.row["source"],right_source=b.row["source"],left_offset=a.row["offset"],right_offset=b.row["offset"],
                left_role=a.frame.role,right_role=b.frame.role,condition=a.row["condition"],checkpoint_sha256=a.row["checkpoint_sha256"],
                **x))
    summaries=[]
    for (p,k,s),values in sorted(stats.items()):
        tot={name:sum(x[name] for x in values) for name in ("n","views")}
        subset=[a for a in members if (a["panel"],a["type"],a["split"])==(p,k,s)]
        summaries.append(dict(panel=p,type=k,split=s,groups=len(values),prefixes=tot["n"],
            unique_structures=len({x["structure_id"] for x in subset}) if p!="P38" else None,
            unique_requests=len({x["structure_id"] for x in subset}) if p=="P38" else None,average_group_size=tot["n"]/len(values),
            mismatch_token_groups=sum(v["label_token_variants"]>1 for v in values),
            mismatch_event_groups=sum(v["next_event_variants"]>1 for v in values),
            support_mismatch_groups=sum(v["supports_count"]>1 for v in values),
            distinct_graph_groups=sum(v["graph_states"]>1 for v in values),
            position_range=[min(v["min_len"] for v in values),max(v["max_len"] for v in values)],
            legal_support_range=[min(v["support_min"] for v in values),max(v["support_max"] for v in values)],
            nodes_range=[min(v["nodes_min"] for v in values),max(v["nodes_max"] for v in values)],
            edges_range=[min(v["edges_min"] for v in values),max(v["edges_max"] for v in values)]))
    summaries.extend(dict(panel=p,type=k,split=s,groups=0,prefixes=0,unique_structures=0) for p,k,s in [
        ("D20000","same_partial_graph","train"),("P38","same_partial_graph","archived_rollout")] if (p,k,s) not in stats)
    emit(M/"P108_prefix_group_manifest.csv",members,FIELDS)
    emit(R/"P108_group_support_statistics.csv",summaries)
    emit(R/"P108_group_dispersion.csv",dispersion)
    emit(D/"archived_prefix_pair_metrics.csv",details)
    return summaries,details

def write_stats(stats,details):
    out=[]
    for row in stats:
        p,k,s=(row[f] for f in ("panel","type","split"))
        data=[x for x in details if (x["panel"],x["type"],x["split"])==(p,k,s)]
        for field in ("raw_lexical_js","aligned_js","aligned_tv","aligned_kl_i_to_j","rank_spearman","matched_event_nll_delta"):
            values=[r[field] for r in data if r[field] is not None]
            out.append(dict(panel=p,type=k,split=s,metric=field,pairs=len(values),**quant(values),
                status="DESCRIPTIVE_ARCHIVED" if values else "NOT AVAILABLE: missing matched full logits or semantic support"))
    emit(R/"P108_prefix_drift_results.csv",out)

if __name__=="__main__":
    import os
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    a,base,exposures,views,crossover=collect_equivalents()
    b,d20=collect_d20000(base)
    c,p38=collect_p38()
    stats,pairs=group_outputs(a|b|c)
    write_stats(stats,pairs)
    emit(M/"P108_group_source_sha256.csv",(dict(path=k,sha256=v[0],seal=v[1]) for k,v in sorted(TRACK.items())))
    save(M/"group_build_summary.json",dict(p104_structures=exposures,unique_certified_views=views,cross_split_views=crossover,
         d20000=d20,p38=p38,group_census=stats,pair_count=len(pairs),
         evidence="group keys observed tokens only; stored teacher/rollout tokens retained as distinct outcomes"))

