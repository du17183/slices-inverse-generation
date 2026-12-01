"""Link P29 views and recheck strict graph witnesses and saved E3 evidence."""
from collections import defaultdict,Counter
import re,time

from common103 import *
from equivalence_validator import direct, parse,raw_fingerprint
from periodic_graph_analysis import composition


def chosen(tags):
    return [g for _,g in sorted((digest("P103-audit:"+g),g) for g in tags)[:8]]


def load_groups():
    f=auth(29,"data/train_views.json")
    tr={r["group"]:r for r in read(f)}
    f=auth(29,"data/validation_views.json")
    va={r["group"]:r for r in read(f)}
    assert len(tr)==1847 and len(va)==238 and not set(tr)&set(va)
    return tr,va


def geometry_recheck(parent_rows,views,pairs,source):
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)
    selected=chosen([g for g,rec in parent_rows.items() if rec["alternate"]])
    data=defaultdict(dict)
    needed=set(selected)|{r["group"] for r in pairs}
    for name in ("reconstruction_pilot.jsonl.gz","reconstruction_remaining.jsonl.gz"):
        for root in stream(auth(20,"data/"+name)):
            if root["group"] not in needed:continue
            data[root["group"]].update({v["view_id"]:v.get("structure") for v in root["views"]})
    results=[]
    for g in selected:
        record=parent_rows[g]
        orig=Structure.from_str(source[g]["CIF"],fmt="cif")
        seen=[record["canonical"],*record["alternate"]]
        for q in seen:
            b=Structure.from_dict(data[g][q["id"]])
            flags=[bool(matcher.fit(orig,b)),bool(matcher.fit(b,orig))]
            assert all(flags),(g,q["id"])
            results.append(dict(group=g,view=q["id"],comparison="archived_to_source",forward=flags[0],reverse=flags[1]))
    for q in pairs:
        g=q["group"]
        left,right=[Structure.from_dict(data[g][int(q[x])]) for x in ("first","second")]
        flags=(bool(matcher.fit(left,right)),bool(matcher.fit(right,left)))
        assert not all(flags)
        results.append(dict(group=g,view=q["second"],other_view=q["first"],comparison="quarantined_direct_pair",forward=flags[0],reverse=flags[1]))
    csvout(R/"P103_geometry_readonly_recheck.csv",results)
    return dict(groups_rechecked=len(selected),source_certified=sum(r["comparison"]=="archived_to_source" for r in results),
                failures_rechecked=len(pairs),source_ids=selected)


def main():
    start=time.monotonic()
    tr,va=load_groups()
    parent=tr|va
    src={r["Group_ID"]:r for r in rows(auth(26,"reports/P26_dataset_A_manifest.csv"))}
    existing={(r["group"],int(r["view"])):r for r in stream(auth(53,"data/graphs_and_witnesses.jsonl.gz"))}
    historical={(q["group"],v["view_id"]):v for q in stream(auth(20,"data/encoding.jsonl")) for v in q["views"]}
    ledger=rows(auth(29,"data/view_reconciliation.csv"))
    pairs=rows(auth(29,"data/all_geometry_pair_flags.csv"))
    assert len(ledger)==10738 and len(pairs)==11
    denied={q["group"] for q in pairs}
    ages=defaultdict(list)
    meta=[]
    split={}
    exact_map={}
    hist={g:parse(r["SLICES"]) for g,r in src.items() if g in parent}
    after=Counter()
    for q in ledger:
        g=q["group"]
        vi=int(q["view_id"])
        s=src[g]
        b=parse(q["view_slices"])
        a=hist.get(g)
        old=historical.get((g,vi),{})
        link=existing.get((g,vi),{})
        preferred=(link.get("witnesses") or [None])[0]
        try:
            result=direct(a,b,preferred)
        except (AssertionError,ValueError,RuntimeError) as exc:
            result=None
            after[type(exc).__name__]+=1
        active=parent.get(g)
        if active is not None:
            assert q["source_cif_sha256"]==active["source_cif_sha"]==s["CIF_SHA256"] and q["source_slices_sha256"]==digest(s["SLICES"])
        available=is_alt=False
        expect=False
        if active is not None:
            is_alt=vi in {v["id"] for v in active["alternate"]}
            available=is_alt or vi==active["canonical"]["id"]
            expect=truth(q["eligible_training_view"]) is True
        if is_alt:
            assert g not in denied and result,(g,vi,q["exclusion"],link.get("status"))
            assert (q["bidirectional_source_match"],q["same_group_geometry_certified"],q["native_graph"])==("MATCH","True","True")
        gid=raw_fingerprint(a) if a else None
        exact=(gid,result[0]) if result else None
        old_ex={}
        if link.get("events"):
            value=link["events"]
            old_ex=dict(prefix_checkpoints=len(value),matching_committed=sum(t["same_committed"] for t in value),
                        equal_remaining_multiset=sum(t["remaining_exact"] for t in value))
        item=dict(dataset="P29",structure_id=g,material_ids=s.get("Source_Material_IDs"),split=q["split"],view_id=vi,
                  original_slices=s["SLICES"],view_slices=q["view_slices"],original_cif_sha256=q["source_cif_sha256"],
                  original_graph_sha256=gid,view_graph_sha256=raw_fingerprint(b) if b else None,
                  scoped_witness_fingerprint=gid if result else None,view_slices_sha256=digest(q["view_slices"]),
                  parser=b is not None,native_checked=q["native_graph"],node_map=list(result[0]) if result else None,
                  edge_slot_map=result[1] if result else None,voltage_map="t_view=sign*t_source; U=I; switching=0" if exact else None,
                  level1="CERTIFIED" if result else "NOT_CERTIFIED",level2="CERTIFIED" if result else "UNKNOWN",
                  level3_source_receipt=q["bidirectional_source_match"],historical_E3_group_pass=truth(q["same_group_geometry_certified"]),
                  E3_for_training="CERTIFIED" if is_alt and g in tr else "CERTIFIED_VALIDATION" if is_alt else "NOT_CLAIMED",
                  params_family="NOT_TESTED_ON_VIEW",method="P20 official randomized serialization" if truth(q["official"]) and not truth(q["canonical"]) else
                      "source" if truth(q["canonical"]) else "historical supplemental",
                  historical_official=truth(q["official"]),historical_exclusion=q["exclusion"],admitted_for_historical_roster=available,
                  usable_alt=is_alt,eligible_training_receipt=expect,tokens=int(q["tokens"]),
                  P20_reindexed_nodes=old.get("reindexed_atoms"),P20_edge_order_changed=old.get("edge_order_changed"),**old_ex)
        ages[g].append(item)
        meta.append(item)
    counts=Counter()
    exclusion=Counter()
    groupstats=[]
    master=[]
    identity_keys=defaultdict(set)
    for g in sorted(src):
        s=src[g]
        p=parent.get(g)
        gl=ages[g]
        admit=[r for r in gl if r["usable_alt"]]
        reason=Counter(k for r in gl if not r["usable_alt"] and r["method"]!="source" for k in r["historical_exclusion"].split("|") if k)
        if g in tr and not admit:
            exclusion.update(reason if reason else {"NO_CANDIDATE_OR_IDENTICAL_ONLY":1})
        split[g]=s["Split"]
        cid=s["CIF_SHA256"]
        mids=re.findall(r"\b(?:mp|mvc)-[\w-]+",s["Source_Material_IDs"])
        identity_keys["cif",cid].add(s["Split"])
        identity_keys["src_slices",digest(s["SLICES"])].add(s["Split"])
        for m in mids:identity_keys["material",m].add(s["Split"])
        for q in admit:identity_keys["admitted_view_text",q["view_slices_sha256"]].add(s["Split"])
        gph=hist.get(g)
        master.append(dict(structure_id=g,split=s["Split"],cif_sha256=cid,material_ids=mids,
                           historical_usable_alts=len(admit),original_slices_sha=digest(s["SLICES"]),
                           train_roster=g in tr,validation_roster=g in va))
        if p:
            assert len(p["alternate"])==len(admit)
            counts[f"{s['Split']}_n_structures"]+=1
            counts[f"{s['Split']}_alt_views"]+=len(admit)
            counts[f"{s['Split']}_alt_groups"]+=bool(admit)
            groupstats.append(dict(structure_id=g,split=s["Split"],n_alt=len(admit),n_total_for_model=1+len(admit),
                 length_including_eos=len(s["SLICES"].split())+1,n_nodes=len(gph.elements) if gph else None,
                 n_edges=len(gph.edges) if gph else None,excluded_view_reason=reason,
                 alternatives_reindexed=sum(bool(q["P20_reindexed_nodes"]) for q in admit),
                 alternatives_edge_reordered=sum(bool(q["P20_edge_order_changed"]) for q in admit),
                 admitted_alt_token_counts=Counter(w for q in admit for w in q["view_slices"].split())))
    overlaps=[dict(key=k,id=v,splits=sorted(s)) for (k,v),s in identity_keys.items() if len(s)>1]
    text_train={r["view_slices_sha256"] for r in meta if r["split"]=="train" and r["admitted_for_historical_roster"]}
    refs=defaultdict(set)
    for s in src.values():refs[digest(s["SLICES"])].add(s["Split"])
    shared=[v for v in text_train if refs[v]&{"val","validation","test"}]
    assert not shared
    assert counts["train_n_structures"]==1847 and counts["train_alt_groups"]==1734
    seen_splits={}
    for x in meta:
        p=seen_splits.setdefault(x["structure_id"],x["split"])
        assert p==x["split"]
    samples=geometry_recheck(parent,meta,pairs,src)
    csvout(M/"P103_equivalent_view_manifest.csv",meta)
    csvout(M/"P103_structure_identity_manifest.csv",master)
    csvout(M/"P103_data_split_manifest.csv",[{k:q[k] for k in ("structure_id","split","cif_sha256","material_ids","train_roster","validation_roster")} for q in master])
    csvout(R/"P103_equivalent_view_statistics.csv",groupstats)
    write(D/"P103_equivalence_audit.json",dict(admission=counts,scanned=len(meta),sources=len(src),negative_admission_reasons=exclusion,
        cross_split_exact_keys=overlaps,admitted_train_view_text_overlap_with_heldout_source=len(shared),quarantined_paired=len(pairs),
        quarantined_groups=sorted(denied),read_only_geometry_recheck=samples,historical_equivalence_attempts_by_state=Counter((r["level1"] for r in meta)),
        failures=after,wall_s=time.monotonic()-start))
    print("P103 audit complete",dict(counts),samples,flush=True)

if __name__=="__main__":
    main()
