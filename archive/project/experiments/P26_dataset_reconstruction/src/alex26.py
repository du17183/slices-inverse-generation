"""Reconstruct the exact-string conflict ledger and unknown-identity test alerts."""
from collections import Counter,defaultdict
import csv
from decimal import Decimal
from itertools import permutations
import math
import os
import time

import numpy as np
from audit_alex import canonical,split_graph

from io26 import CONTRACT,FROZEN,HERE,ROOT,SPLITS,csv_out,digest,json_out,load,rows,text_sha

SOURCE=FROZEN/"raw/alex_crystalnn_bandgap_nonmetal_shuffled.csv"
RAW_REL=SOURCE.relative_to(ROOT)
VOCAB=set(load(FROZEN/"splits/split_manifest_v2.json")["vocab"])


def aligned_split():
    mappings=rows(FROZEN/"metadata/structure_groups.csv")
    pairs=defaultdict(list)
    for split in SPLITS:
        tab=rows(FROZEN/"splits"/f"{split}.csv")
        indexes={int(r["row"]):r for r in mappings if r["split"]==split}
        for i,r in enumerate(tab):
            text=r["SLICES"].strip()
            elem,edges,header=split_graph(text)
            pairs[canonical(elem,edges)].append((split,i,indexes[i]["group_id"],text,elem,edges,header,r["band_gap"]))
    return pairs


def witness(elems,edges,other,other_edges):
    # Match occurrence order within each element. This is precisely the
    # stable node ordering used for the lookup key.
    source_order=sorted(range(len(elems)),key=elems.__getitem__)
    target_order=sorted(range(len(other)),key=other.__getitem__)
    remap=dict(zip(source_order,target_order))
    def tidy(items):
        return {(u,v,x,y,z) if u<=v else (v,u,-x,-y,-z) for u,v,x,y,z in items}
    goal=tidy(other_edges)
    axes=[]
    for p in permutations(range(3)):
        transformed=tidy((remap[e[0]],remap[e[1]],*(e[j+2] for j in p)) for e in edges)
        if transformed==goal:
            axes.append(p)
    return dict(stable_atom_permutation=" ".join(str(remap[i]) for i in range(len(remap))),
                nonidentity_atom_witness=any(k!=v for k,v in remap.items()),
                axis_permutation_candidates="|".join(",".join(map(str,p)) for p in axes),
                identity_axes_possible=(0,1,2) in axes,
                witness_exists=bool(axes))


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    begin=time.monotonic()
    old=[]
    by=defaultdict(list)
    mismatches=[]
    with SOURCE.open(newline="") as handle:
        for i,row in enumerate(csv.reader(handle),1):
            if len(row)!=2 or not math.isfinite(float(row[1])):
                raise ValueError((i,len(row)))
            text,val=row
            text=text.strip()
            old.append((text,val))
            by[text].append((i,val))
    conflicts={}
    statuses=Counter()
    spreads=[]
    for text,parent in by.items():
        unique=sorted({Decimal(v) for _,v in parent})
        if len(unique)<=1:
            if len(parent)>1:
                statuses["same_text_same_label_groups"]+=1
            continue
        width=unique[-1]-unique[0]
        spreads.append(float(width))
        for cut in ("0.01","0.1","0.35","1.0"):
            statuses[f"conflict_Δgap_ge_{cut}"]+=width>=Decimal(cut)
        k=text_sha(text)
        conflicts[text]=dict(conflict_id="AXG-"+k,SLICES=text,Source_Rows_1Based="|".join(str(i) for i,_ in parent),
            Band_Gap_Distinct_eV="|".join(str(v) for v in unique),
            Band_Gap_Individual_eV="|".join(v for _,v in parent),
            Count=len(parent),Distinct_Count=len(unique),
            Span_eV=str(width),CIF_Available=False,Structure_ID="",Structure_Equivalence="UNKNOWN",
            Property_Source="SLICES/MatterGPT release artifact, per-row source unmapped",
            Calculation_Method="UNKNOWN",Class="E",Disposition="QUARANTINE")
    csv_out("data/old_alex_conflict_groups.csv",conflicts.values())
    ref=aligned_split()
    overlaps=[]
    test_rows=set()
    seen=Counter()
    quarantine=HERE/"data/alex_quarantine.csv"
    with quarantine.open("x",newline="") as handle:
        fields=("Dataset_ID","row_id","source_path","source_row_0based","rejection","exact_text_sha",
                "conflict_id","band_gap_eV","test_graph_alert","structure_equivalence","vocab_compatible")
        out=csv.DictWriter(handle,fieldnames=fields)
        out.writeheader()
        for i,(text,val) in enumerate(old,1):
            tokenized=len(text.split())<415 and set(text.split())<=VOCAB
            seen["vocab_compat"]+=tokenized
            reasons=["NO_SOURCE_CIF_OR_STRUCTURE_ID","CALCULATION_TASK_UNKNOWN"]
            try:
                el,edges,header=split_graph(text)
                key=canonical(el,edges)
                seen["lexically_parseable"]+=1
                targets=ref.get(key,[])
            except (ValueError,KeyError,StopIteration,IndexError):
                targets=[]
                reasons.append("LEXICAL_PARSE_FAIL")
            test=False
            diff_group=conflicts.get(text)
            for split,j,group,ft,fel,fedges,fhead,fgap in targets:
                seen[split+"_pair_count"]+=1
                if split!="test":
                    continue
                tests= witness(el,edges,fel,fedges)
                test=True
                test_rows.add(i)
                overlaps.append(dict(Alex_Row_1Based=i,Alex_Text_SHA256=text_sha(text),Alex_SLICES=text,
                    Historic_Gap_eV=val,Frozen_Test_Row_0Based=j,Frozen_Test_Group_ID=group,
                    Frozen_Gap_eV=fgap,Frozen_SLICES=ft,
                    Equal_Full_Text=text==ft,Same_Formula_and_Canonical_Graph=True,
                    Same_Unheadered_Text=text==" ".join(ft.split()[len(fhead.split()):]),
                    Gap_Difference_eV=str(Decimal(val)-Decimal(fgap)),
                    Graph_Key_Checked_As_Exact_Tuple=True,
                    Crystal_Cell_Transformation="UNVERIFIED_NO_CIF",
                    Crystal_Structural_Equality="UNVERIFIED_NO_CIF",Action="QUARANTINE",**tests))
            if test:
                reasons.append("FROZEN_TEST_GRAPH_BODY_ALERT")
            if diff_group:
                reasons.append("BAND_GAP_CONFLICT_E")
            if not tokenized:
                reasons.append("VOCAB_OR_WINDOW")
            out.writerow(dict(Dataset_ID="P26-ALEX-TWOCOLUMN-v1",row_id=f"AX:{i}",source_path=str(RAW_REL),
                source_row_0based=i-1,rejection="|".join(reasons),exact_text_sha=text_sha(text),
                conflict_id="" if not diff_group else diff_group["conflict_id"],band_gap_eV=val,
                test_graph_alert=test,structure_equivalence="UNKNOWN",vocab_compatible=tokenized))
    csv_out("data/alex_frozen_test_alerts.csv",overlaps)
    phases=dict(rows=len(old),sha256=digest(SOURCE),unique_strings=len(by),
        extra_repeat_rows=len(old)-len(by),conflict_groups=len(conflicts),
        conflict_physical_rows=sum(r["Count"] for r in conflicts.values()),
        conflict_stats=dict(statuses),conflict_multiplicity=dict(Counter(x["Count"] for x in conflicts.values())),
        gap_span_quantiles=list(map(float,np.quantile(spreads,[0,.1,.25,.5,.75,.9,1]))),
        structure_class_counts={k:0 for k in "ABCD"}|{"E":len(conflicts)},
        overlap_row_count=len(test_rows),overlap_pair_count=len(overlaps),
        overlap_test_groups=len({r["Frozen_Test_Group_ID"] for r in overlaps}),
        overlap_unique_rawstrings=len({r["Alex_SLICES"] for r in overlaps}),
        overlap_recovered_identities=0,overlap_representations=dict(
            atom_witness_nonidentity=sum(r["nonidentity_atom_witness"] for r in overlaps),
            only_nonidentity_axes=sum(not r["identity_axes_possible"] and r["witness_exists"] for r in overlaps),
            literal_unheadered_match=sum(r["Same_Unheadered_Text"] for r in overlaps),
            byte_checked_witness=sum(r["witness_exists"] for r in overlaps),
            same_gap_numeric=sum(Decimal(r["Gap_Difference_eV"])==0 for r in overlaps)),
        other_counts=dict(seen),seconds=time.monotonic()-begin)
    json_out("data/alex_audit.json",phases)
    print(phases,flush=True)


if __name__=="__main__":
    main()
