"""Recheck native periodic views and all relevant pairwise geometries before admission."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from functools import lru_cache
import gzip
import hashlib
import json
import os
import subprocess
import time

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from io29 import *
from structures26 import comparator,pair,composition_key,molecule,native_model
from audit_alex import split_graph

SOURCE=P20/"data"
SOURCES={}
BINS={}
PROTECTED_TEXT=set()
ELIGIBLE=set()
DUPLICATES=set()
P26_ALERT=set()


@lru_cache(maxsize=2048)
def cif(g):
    return molecule(SOURCES[g]["CIF"])


def native(text):
    words=text.split()
    if not words or len(words)>=WINDOW or any(t not in STOI or t in ("<",">") for t in words):
        return False,False,"TOKEN_OR_SPECIAL"
    try:
        elems,edges,_=split_graph(text)
        if len(elems)>20:
            return False,False,"UNADDRESSABLE"
        encoder=native_model()
        encoder.from_SLICES(text,strategy=4,fix_duplicate_edge=False)
    except Exception as exc:
        return False,False,type(exc).__name__+":"+str(exc)
    np.random.seed(251122)
    try:
        return True,bool(encoder.check_SLICES(text,strategy=4,dupli_check=False,graph_rank_check=True)),""
    except Exception as exc:
        return True,False,type(exc).__name__+":"+str(exc)


def standard(st):
    return st.get_reduced_structure("niggli").get_primitive_structure(tolerance=.15)


def issue_details(g,i,j,parents,clips,m,gflags):
    l,r=clips[i],clips[j]
    before=pair(m,l,r)
    try:
        after=pair(m,standard(l),standard(r))
    except (ValueError,ArithmeticError) as err:
        after=type(err).__name__
    try:
        rms=m.get_rms_dist(l,r)
    except Exception:
        rms=None
    return dict(group=g,first=i,second=j,original_p20_pair="FAIL",p29_both_directions=before,
        primitive_reduced_sensitivity=after,same_graph_witness=parents[i]["witness"] and parents[j]["witness"],
        same_canonical_graph=parents[i]["canonical"]==parents[j]["canonical"],
        same_number_species=len(l)==len(r),left_volume=l.volume,right_volume=r.volume,
        left_source_recheck=gflags[i],right_source_recheck=gflags[j],matcher_rms=rms,
        disposition="QUARANTINE_ALL_ALTERNATE_VIEWS_FROM_PARENT")


def check(task):
    en,r=task
    g=en["group"]
    orig=SOURCES[g]
    assert en["split"]==r["split"]==orig["Split"]
    e={x["view_id"]:x for x in en["views"]}
    q={x["view_id"]:x for x in r["views"]}
    assert e.keys()==q.keys()
    seed=f"DEV:{g}"
    anchor_idx=next(i for i,v in e.items() if v["source"])
    canonical=e[anchor_idx]["slices"]
    assert canonical==orig["SLICES"] and seed==orig["Structure_ID"]
    clips={}
    m=comparator()
    gflags={}
    vocab={}
    for i,v in e.items():
        u=q[i]
        assert (v["source"],v["official"],g,i)==(u["source"],u["official"],u["group"],u["view_id"])
        vocab[i]=native(v["slices"])
        if u.get("structure") and u.get("stages")==3:
            s=Structure.from_dict(u["structure"])
            assert s.is_ordered and s.volume>0
            clips[i]=s
            gflags[i]=pair(m,s,cif(g))
    diagnosed=[]
    for i,j,flag in r["pairs"]:
        if not flag and q[i]["match_source"] and q[j]["match_source"] and e[i]["official"] and e[j]["official"]:
            diagnosed.append(issue_details(g,i,j,e,clips,m,gflags))
    geometric={i for i,u in q.items() if i in clips and u["status"]=="CERTIFIED_SOURCE_MATCH" and
               u["geometry_guard"] and u["composition_preserved"] and gflags[i]=="MATCH"}
    pair_flags={(i,j):pair(m,clips[i],clips[j]) for i,j in combinations(sorted(geometric),2)}
    unexpected=[(i,j,new) for (i,j),new in pair_flags.items() if new!="MATCH"]
    unresolved=bool(diagnosed or unexpected)
    usable=[]
    ledger=[]
    for i,v in e.items():
        words=v["slices"].split()
        parse,graph,err=vocab[i]
        reason=[]
        refs=[]
        if not parse or not graph:
            reason.append("NATIVE_REJECT")
        if not v["witness"] or not v["fixed_vocab"] or not v["window415"] or en.get("source_nonunit_images") not in (0,):
            reason.append("PERIODIC_WITNESS_OR_ENCODING_REJECT")
        if i not in geometric:
            reason.append("SOURCE_3D_NOT_BIDIRECTIONAL")
        if anchor_idx not in geometric:
            reason.append("CANONICAL_GEOMETRY_NOT_CERTIFIED")
        if unresolved:
            reason.append("PARENT_NONTRANSITIVE_OR_AMBIGUOUS")
        if len(words)!=len(canonical.split()):
            reason.append("UNEQUAL_TRUE_TARGET_TOKENS")
        if v["slices"] in DUPLICATES or v["slices"] in PROTECTED_TEXT:
            reason.append("TEXT_COLLISION_OR_HELDOUT")
        if (g,i) in P26_ALERT:
            reason.append("P26_TEST_ENDPOINT_MATCH")
        if i in geometric:
            for other in BINS[composition_key(clips[i].composition)]:
                if other==g:
                    continue
                flag=pair(m,clips[i],cif(other))
                if flag!="DISTINCT":
                    refs.append(f"{other}:{SOURCES[other]['Split']}:{flag}")
        if refs:
            reason.append("OTHER_GROUP_GEOMETRY_MATCH_OR_AMBIGUOUS")
        if not v["official"] and not v["source"]:
            reason.append("NO_OFFICIAL_PROVENANCE")
        if not reason:
            usable.append(dict(id=i,slices=v["slices"]))
        if g not in ELIGIBLE:
            reason.append("NOT_ALLOWED_P26_TRAIN" if orig["Split"]=="train" else "VALIDATION_ONLY")
        ledger.append(dict(group=g,split=orig["Split"],source_cif_id=orig["Source_CIF_Index"],
             source_cif_sha256=orig["CIF_SHA256"],source_slices_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
             view_id=i,official=v["official"],canonical=v["source"],view_slices=v["slices"],
             snapshot_eform_ev_atom=orig["Formation_Energy_eV_per_atom"],snapshot_band_gap_ev=orig["Band_Gap_eV"],
             crystal_system=orig["Crystal_System"],eligible_training_view=not reason,exclusion="|".join(reason),
             parse=parse,native_graph=graph,parse_detail=err,bidirectional_source_match=gflags.get(i,"NO_CIF"),
             historical_reconstruction_status=q[i]["status"],same_group_geometry_certified=not unresolved,
             other_group_matches="|".join(refs),tokens=len(words)+1))
    # The original canonical row stays in every experimental arm even if some alternative
    # views do not reproduce the source after relaxation. Never assign those alternatives its label.
    cview=dict(id=anchor_idx,slices=canonical)
    sdict=dict(group=g,source_cif_sha=orig["CIF_SHA256"],canonical=cview,
              alternate=[x for x in usable if x["id"]!=anchor_idx],Energy=float(orig["Formation_Energy_eV_per_atom"]),
              Crystal_System=orig["Crystal_System"])
    return ledger,sdict,diagnosed,unexpected,len(pair_flags)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    t=time.monotonic()
    pats={"/data/encoding.jsonl","/data/reconstruction_pilot.jsonl.gz","/data/reconstruction_remaining.jsonl.gz"}
    selection=[l for l in (P20/"SHA256SUMS").read_text().splitlines() if any(l.endswith(p) for p in pats)]
    assert len(selection)==3
    subprocess.run(["sha256sum","--quiet","-c","-"],input="\n".join(selection)+"\n",text=True,cwd=P20,check=True)
    for root in (P26,P27):
        subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=root,check=True)
    global SOURCES,BINS,PROTECTED_TEXT,ELIGIBLE,DUPLICATES,P26_ALERT
    SOURCES={r["Group_ID"]:r for r in rows(P26/"reports/P26_dataset_A_manifest.csv")}
    assert len(SOURCES)==2379
    ELIGIBLE={r["Group_ID"] for r in rows(P27/"data_manifest/A_train.csv")}
    assert len(ELIGIBLE)==1847 and all(SOURCES[g]["Split"]=="train" for g in ELIGIBLE)
    BINS=defaultdict(list)
    for g,r in SOURCES.items():
        # Same reduced elemental composition buckets derived from the verified source formula.
        from pymatgen.core import Composition
        BINS[composition_key(Composition(r["Composition"]))].append(g)
    PROTECTED_TEXT={r["SLICES"] for r in SOURCES.values() if r["Split"]!="train"}
    # A validation view is not a text collision with itself, hence validation auxiliaries
    # use only alternates absent in any canonical held-out text.
    P26_ALERT={(r["group"],int(r["view"])) for r in rows(P26/"data/p20_test_endpoint_matches.csv")}
    history={}
    for scope in ("pilot","remaining"):
        with gzip.open(SOURCE/f"reconstruction_{scope}.jsonl.gz","rt") as f:
            for line in f:
                rec=json.loads(line)
                assert rec["group"] not in history
                history[rec["group"]]=rec
    with (SOURCE/"encoding.jsonl").open() as f:
        encoded=[json.loads(line) for line in f]
    assert len(history)==len(encoded)==2141
    owners=defaultdict(set)
    for en in encoded:
        assert en["split"] in ("train","val")
        for v in en["views"]:
            owners[v["slices"]].add(en["group"])
    DUPLICATES={k for k,v in owners.items() if len(v)>1}
    ledger=[]
    train=[]
    val=[]
    diagnoses=[]
    new_flags=[]
    b=0
    with ProcessPoolExecutor(max_workers=28) as workers:
        for i,(rec,s,diagnosed,new,pairs) in enumerate(workers.map(check,[(q,history[q["group"]]) for q in encoded],chunksize=4),1):
            ledger.extend(rec)
            diagnoses.extend(diagnosed)
            new_flags.extend(dict(group=s["group"],first=a,second=b_,status=d) for a,b_,d in new)
            if s["group"] in ELIGIBLE:
                train.append(s)
            elif SOURCES[s["group"]]["Split"]=="val":
                val.append(s)
            b+=pairs
            if i%250==0:
                print("view audit",i,flush=True)
    assert len(train)==1847 and len(val)==238 and len(diagnoses)==11
    assert not (set(x["group"] for x in train)&set(x["group"] for x in val))
    train.sort(key=lambda r:r["group"])
    val.sort(key=lambda r:r["group"])
    assert len(ledger)==10738
    csv_out(DATA/"view_reconciliation.csv",ledger)
    csv_out(DATA/"historical_11_view_pairs.csv",diagnoses)
    csv_out(DATA/"all_geometry_pair_flags.csv",new_flags,["group","first","second","status"])
    dump(DATA/"train_views.json",train)
    dump(DATA/"validation_views.json",val)
    counts={spl:dict(Counter(reason for r in ledger if r["split"]==spl for reason in r["exclusion"].split("|") if reason))
            for spl in ("train","val")}
    hist=Counter(len(r["alternate"])+1 for r in train)
    lock=dict(all_views=len(ledger),train_groups=len(train),validation_groups=len(val),
        train_groups_with_alternative=sum(bool(r["alternate"]) for r in train),
        val_aux_groups=sum(bool(r["alternate"]) for r in val),multi_view_distribution=dict(hist),
        historical_anomalous_pairs=len(diagnoses),historical_anomalous_groups=len({r["group"] for r in diagnoses}),
        heldout_crossmatch_P26=len(P26_ALERT),fresh_pair_flags=len(new_flags),geometry_pairs_compared=b,
        rechecked_token_ok=sum(r["parse"] and r["native_graph"] for r in ledger),audit_reasons=counts,
        artifact_sha={q:digest(DATA/q) for q in ("train_views.json","validation_views.json","view_reconciliation.csv","historical_11_view_pairs.csv")},
        wall_s=time.monotonic()-t)
    dump(DATA/"view_lock.json",lock)
    print(lock,flush=True)


if __name__=="__main__":
    main()
