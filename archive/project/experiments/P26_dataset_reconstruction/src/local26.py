"""Build the versioned engineering pair manifest and the deduplicated B corpus."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import os
import time

import numpy as np

from io26 import CONTRACT,FROZEN,HERE,MINI,ROOT,MP,csv_out,digest,json_out,text_sha
from structures26 import (checked_source_tables, comparable, comparator, composition_key,
                          encode_item, pair)



def build_pairs(values):
    matcher=comparator()
    compare=Counter()
    found=[]
    for (left,a),(right,b) in combinations(values,2):
        lk,rk=left.split(":",2)[:2],right.split(":",2)[:2]
        if lk[0]==rk[0]=="M" and lk[1]!="train" and rk[1]!="train":
            continue
        label=f"{':'.join(lk)}~{':'.join(rk)}"
        compare[label]+=1
        try:
            agreement=pair(matcher,a,b)
        except (ValueError,ArithmeticError,RuntimeError,TypeError,IndexError) as e:
            agreement="ERROR:"+type(e).__name__
        if agreement!="DISTINCT":
            found.append(dict(first=left,second=right,agreement=agreement,pair_type=label))
    return dict(compare),found


def match_mini(frozen,source,raw,mini,struct):
    by_label=defaultdict(list)
    refs=defaultdict(list)
    lookup={}
    for ident,row in mini.items():
        by_label[tuple(round(float(row[k]),10) for k in ("formation_energy_per_atom","band_gap"))].append(ident)
    for key,row in source.items():
        lookup.setdefault((row["material_id"],text_sha(row["cif"])),[]).append(key)
    stat=[]
    receipts={}
    matcher=comparator()
    for idx,row in enumerate(raw):
        key=f"R:{idx}"
        cand=by_label[tuple(round(float(row[k]),10) for k in ("formation_energy_per_atom","band_gap"))]
        equivalent=[]
        uncertain=[]
        for ident in cand:
            src=mini[ident]
            if struct.get(ident) is None or struct.get(key) is None:
                uncertain.append(ident)
                continue
            decision=pair(matcher,struct[key],struct[ident])
            if decision=="MATCH":
                equivalent.append(ident)
            elif decision=="ONE_DIRECTION":
                uncertain.append(ident)
        ids=sorted({mini[x]["material_id"] for x in equivalent})
        raw_ids=[k for x in equivalent for k in lookup.get((mini[x]["material_id"],text_sha(mini[x]["cif"])),[])]
        record=dict(raw_cif_index=idx,candidates=len(cand),candidate_mini_row_ids="|".join(cand),
                    two_way_matches=len(equivalent),matched_MPID="|".join(ids),same_source_CIF_rows="|".join(raw_ids),
                    unresolved="|".join(uncertain),method_task_ids=None)
        stat.append(record)
        receipts[idx]=record
    csv_out("data/development_to_mp20.csv",stat)
    return receipts


class Components:
    def __init__(self, names):
        self.parent={x:x for x in names}

    def root(self,x):
        while x!=self.parent[x]:
            self.parent[x]=self.parent[self.parent[x]]
            x=self.parent[x]
        return x

    def join(self,x,y):
        a,b=self.root(x),self.root(y)
        if a!=b:
            self.parent[max(a,b)]=min(a,b)


def aid(row,record,result):
    confirmed=record["two_way_matches"]>=1 and record["same_source_CIF_rows"]
    status="ENGINEERING_SNAPSHOT_ELIGIBLE" if confirmed and result=="PASS" else "QUARANTINE"
    return dict(Dataset_ID="P26-A-MP20-DEV-v1",Structure_ID=f"DEV:{row['group_id']}",
        Source_Material_IDs=record["matched_MPID"],CIF=row["cif"],CIF_SHA256=text_sha(row["cif"]),
        SLICES=row["SLICES"].strip(),Composition=None,Formation_Energy_eV_per_atom=row["formation_energy_per_atom"],
        Band_Gap_eV=row["band_gap"],Crystal_System=row["crystal_system"],
        Property_Source="pinned Git MP20 release label copied through raw_mp20_dataset_mini.csv",
        Calculation_Method="TASK_METHOD_UNVERIFIED",
        Dataset_Version="SLICES-v4.0.2-dev/mp20-snapshot-P26-a1",
        Group_ID=row["group_id"],Split=row["split"],Frozen_Row=int(row["row"]),
        Source_CIF_Index=int(row["source_cif_index"]),Source_CIF_Row_Ref="data/raw/cifs_filtered.json",
        MP20_source_rows=record["same_source_CIF_rows"],Structure_Matcher_MPDistinctIDs=record["matched_MPID"].count("|")+1 if confirmed else 0,
        Native_Sequence_Check=result,Engineering_Status=status,Eligible_Method_Strict="false")


def join_sequences(frozen,source,struct,scopes,pairs,enc):
    stat=Counter()
    c=[]
    b=[]
    def status(k):
        return enc[k][0] if k in enc else "NOT_ENCODED"

    # The identity graph spans the original MP train data and both protected datasets;
    # choice of representative cannot move a protected compound into B.
    graph=Components([k for k in scopes if struct.get(k) is not None])
    doubtful=set()
    frozen_edges=[]
    mp_project=[]
    mp_original=[]
    for r in pairs:
        a,b_=r["first"],r["second"]
        if r["agreement"]=="MATCH":
            graph.join(a,b_)
        else:
            doubtful.update((a,b_))
        if a.startswith("F:") and b_.startswith("F:"):
            frozen_edges.append(r)
        elif a.startswith("F:") or b_.startswith("F:"):
            mp_project.append(r)
        else:
            mp_original.append(r)
    csv_out("data/matches_original_frozen.csv",frozen_edges,["first","second","agreement","pair_type"])
    csv_out("data/matches_mp20_frozen.csv",mp_project,["first","second","agreement","pair_type"])
    csv_out("data/matches_mp20_mp20.csv",mp_original,["first","second","agreement","pair_type"])
    held={"frozen_heldout_scope":Counter(),"original_mp20_heldout_scope":Counter()}
    protected_exact=set(row["SLICES"].strip() for row in frozen.values() if row["split"]!="train")
    used_text=set()
    by_group=defaultdict(list)
    for k in graph.parent:
        by_group[graph.root(k)].append(k)
    def admission(row):
        typ,a,index=row.split(":",2)
        if typ=="F": return a=="train"
        return a=="train"
    for k in scopes:
        stat["scope"]+=1
        if struct.get(k) is None and admission(k):
            c.append((k,"CIF_PARSE_FAIL"))
    held_rows=[]
    for _,current in sorted(by_group.items()):
        members=sorted(current,key=lambda k:(not k.startswith("F:"),k))
        is_frozen=any(k.startswith(("F:val:","F:test:")) for k in members)
        is_mp=any(k.startswith(("M:val:","M:test:")) for k in members)
        for key in members:
            if key.startswith("M:"):
                if is_frozen:
                    held["frozen_heldout_scope"][key.split(":")[1]]+=1
                if is_mp:
                    held["original_mp20_heldout_scope"][key.split(":")[1]]+=1
            if key.startswith("M:") and is_frozen:
                held_rows.append({"mp20_row_id":key,"frozen_group_matches":"|".join(k for k in members if k.startswith(("F:val:","F:test:"))),
                                  "disposition":"EXCLUDED_FROM_B"})
        candidate=[k for k in members if admission(k)]
        if not candidate:
            continue
        blocked=is_frozen or is_mp or any(k in doubtful for k in members)
        if blocked:
            for key in candidate:
                c.append((key,"FROZEN_HELDOUT_MATCH" if is_frozen else ("ORIGINAL_MP20_HELDOUT_MATCH" if is_mp else "MATCH_AMBIGUOUS")))
            continue
        kept=None
        for key in candidate:
            result,text,_=enc.get(key,("NOT_ENCODED",None,None))
            if result!="PASS":
                c.append((key,result))
                continue
            if text in protected_exact:
                c.append((key,"HELDOUT_EXACT_SLICES"))
                continue
            if kept is not None:
                c.append((key,"DUPLICATE_COMPONENT_OF:"+kept))
                continue
            if text in used_text:
                c.append((key,"EXACT_SEQUENCE_OTHER_COMPONENT"))
                continue
            used_text.add(text)
            kept=key
            typ,a,index=kept.split(":",2)
            row=frozen[kept] if typ=="F" else source[kept]
            cif_path="data/raw/cifs_filtered.json" if typ=="F" else str((MP/f"{a}.csv").relative_to(ROOT))
            idx=row["source_cif_index"] if typ=="F" else row["source_row"]
            group=row["group_id"] if typ=="F" else "P26B_"+text_sha(kept)[:16]
            b.append(dict(Dataset_ID="P26-B-MP20-STRUCTURE-v1",Structure_ID=kept,SLICES=text,
                Composition=struct[kept].composition.reduced_formula,Group_ID=group,Split="train",
                Source_Material_ID=row.get("material_id",""),Source_CIF_Path=cif_path,Source_Row_0Based=idx,
                Source_CIF_SHA256=text_sha(row["cif"]),Source_Split=a,Dataset_Version=("P14 frozen" if typ=="F" else "SLICES-v2.0.0 MP20 reencoded v4.0.2"),
                Source_Relation_To_A=("same frozen train row" if typ=="F" else "new structural component"),
                Group_Members="|".join(members),SLICES_Tokens=len(text.split()),Compatible_183_415=True,
                Native_Sequence_Check="PASS"))
    csv_out("data/mp20_project_heldouts.csv",held_rows)
    return b,c,{k:dict(v) for k,v in held.items()}


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    started=time.monotonic()
    raw,frozen,source,mini=checked_source_tables()
    scopes={**frozen,**source}
    source_ids=Counter(r["material_id"] for r in source.values())
    phases={}
    with ProcessPoolExecutor(max_workers=24) as pool:
        work=[(k,r["cif"]) for d in (scopes,mini) for k,r in d.items()]
        work.extend((f"R:{i}",r["cif"]) for i,r in enumerate(raw))
        struct={}
        errors={}
        for k,s,e in pool.map(comparable,work,chunksize=64):
            struct[k]=s
            if e:
                errors[k]=e
        phases["parse_s"]=time.monotonic()-started
        print("P26 CIF parse",len(struct),len(errors),round(phases["parse_s"],2),flush=True)
        receipts=match_mini(frozen,source,raw,mini,struct)
        queries=defaultdict(list)
        for key in scopes:
            if struct[key] is not None:
                queries[composition_key(struct[key].composition)].append((key,struct[key]))
        pair_counts=Counter()
        pairs=[]
        for counts,result in pool.map(build_pairs,queries.values(),chunksize=64):
            pair_counts.update(counts)
            pairs.extend(result)
        phases["match_elapsed_s"]=time.monotonic()-started
        print("P26 match",sum(pair_counts.values()),len(pairs),round(phases["match_elapsed_s"],2),flush=True)
        work=[(k,struct[k],r["SLICES"].strip()) for k,r in frozen.items() if struct[k] is not None]
        work.extend((k,struct[k],None) for k in source if k.startswith("M:train:") and struct[k] is not None)
        enc={}
        for index,(k,stat,t,e) in enumerate(pool.map(encode_item,work,chunksize=32),1):
            enc[k]=(stat,t,e)
            if index%2000==0:
                print("P26 encode",index,round(time.monotonic()-started,2),flush=True)
    phases["encode_elapsed_s"]=time.monotonic()-started
    a=[]
    q=[]
    for key,row in frozen.items():
        result=enc.get(key,("CIF_PARSE_FAIL",None,None))[0]
        r=aid(row,receipts[int(row["source_cif_index"])],result)
        r["Composition"]=struct[key].composition.reduced_formula if struct[key] else None
        if r["Engineering_Status"]=="ENGINEERING_SNAPSHOT_ELIGIBLE":
            a.append(r)
        else:
            q.append(dict(Dataset_ID="P26-A-CANDIDATE-v1",row_id=key,source_path=r["Source_CIF_Row_Ref"],
               source_row_0based=r["Source_CIF_Index"],rejection="A_ENGINEERING_ADMISSION_"+result,
               exact_text_sha=text_sha(r["SLICES"])))
    b,reasons,comp=join_sequences(frozen,source,struct,scopes,pairs,enc)
    for key,reason in reasons:
        typ,split,i=key.split(":")
        row=scopes[key]
        path=f"repositories/SLICES/data/mp20/{split}.csv" if typ=="M" else "data/raw/cifs_filtered.json"
        j=row["source_row"] if typ=="M" else row["source_cif_index"]
        q.append(dict(Dataset_ID="P26-MP20-ORIGINAL-v1" if typ=="M" else "P26-FROZEN-DEV-v1",
                      row_id=key,source_path=path,source_row_0based=j,rejection=reason,
                      error=errors.get(key,enc.get(key,(None,None,None))[2]),
                      exact_text_sha=text_sha(enc[key][1]) if key in enc and enc[key][1] else ""))
    csv_out("reports/P26_dataset_A_manifest.csv",a)
    csv_out("reports/P26_dataset_B_manifest.csv",b)
    csv_out("data/local_quarantine.csv",q)
    csv_out("data/local_encoding.csv",({"row_id":k,"status":v[0],"text_sha":text_sha(v[1]) if v[1] else "",
               "body_tokens":len(v[1].split()) if v[1] else "", "error":v[2]} for k,v in enc.items()),
               ["row_id","status","text_sha","body_tokens","error"])
    frozen_cmp=[r for r in pairs if r["first"].startswith("F:") and r["second"].startswith("F:")]
    evidence=dict(raw_row_count=len(raw),A_engineering_by_split=dict(Counter(r["Split"] for r in a)),
        A_number_method_strict=0,raw_source_cif_match_counts=dict(Counter(str(bool(r["same_source_CIF_rows"])) for r in receipts.values())),
        raw_source_mp_id_support=dict(Counter(str(r["two_way_matches"]) for r in receipts.values())),
        B_total=len(b),B_relation=dict(Counter(r["Source_Relation_To_A"] for r in b)),
        B_unique_slices=len({r["SLICES"] for r in b}),B_source_breakdown=dict(Counter(r["Structure_ID"].split(":")[0] for r in b)),
        B_quarantine=dict(Counter(r["rejection"].split(":")[0] for r in q)),
        same_frozen_match_records=frozen_cmp,heldout_spread=comp,structure_match_candidates=dict(pair_counts),
        structure_match_agreements=dict(Counter(r["agreement"].split(":")[0] for r in pairs)),
        parse_error_count=len(errors),parse_error_groups=dict(Counter(k.split(":")[0] for k in errors)),
        MP20_unique_source_ids=len(source_ids),MP20_repeated_ids=sum(x>1 for x in source_ids.values()),
        MP20_source_count=dict(Counter(r["source_split"] for r in source.values())),
        encoding_by_partition={v:dict(Counter(x[0] for k,x in enc.items() if k.startswith(v))) for v in ("F:train","F:val","F:test","M:train")},
        timing=phases,final_s=time.monotonic()-started)
    json_out("data/local_dataset_summary.json",evidence)
    print("P26 local complete",evidence["A_engineering_by_split"],evidence["B_total"],flush=True)


if __name__=="__main__":
    main()
