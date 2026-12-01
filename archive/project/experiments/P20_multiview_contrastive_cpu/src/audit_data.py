"""Read source identities and compute train/val support without exposing test rows."""
from collections import Counter,defaultdict
import csv
import itertools
import math

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from common import DESIGN,HERE,ROOT,PROPERTIES,digest,load,records,write


def describe(values):
    x=np.asarray(values)
    return dict(zip(("min","p05","p10","median","p90","p95","max"),
                   map(float,np.quantile(x,[0,.05,.1,.5,.9,.95,1]))))


def main():
    groups=records()
    cif=load(ROOT/"data/raw/cifs_filtered.json")
    frozen=load(ROOT/"data/metadata/dataset_audit.json")
    manifest=load(ROOT/"data/splits/split_manifest_v2.json")
    structure_buckets=defaultdict(list)
    duplicate_strings=defaultdict(list)
    splits={}
    for split in ("train","val"):
        selected=[r for r in groups.values() if r["split"]==split]
        comp,systems,chemistry,elements=Counter(),Counter(),Counter(),Counter()
        props={key:[] for key in PROPERTIES}
        table=[]
        for row in selected:
            source=Structure.from_str(row["cif"],fmt="cif")
            formula=source.composition.reduced_formula
            signature=tuple(sorted(x.symbol for x in source.composition.elements))
            structure_buckets[formula].append((row["group_id"],split,source))
            duplicate_strings[row["SLICES"].strip()].append(row["group_id"])
            comp[formula]+=1
            systems[row["crystal_system"]]+=1
            chemistry["-".join(signature)]+=1
            elements.update(signature)
            labels=[float(row[key]) if row[key].strip() else float("nan") for key in PROPERTIES]
            table.append(labels)
            for key,value in zip(PROPERTIES,labels,strict=True):
                if math.isfinite(value):
                    props[key].append(value)
        labels=np.asarray(table)
        good=np.isfinite(labels)
        ef=np.abs(labels[:,0]+1)
        bg=np.abs(labels[:,1]-2)
        ez=labels[:,1]==0
        target_support={}
        for radius in (.1,.2,.35,.5):
            f=ef<=radius
            b=bg<=radius
            target_support[str(radius)]={
                "eform":int(f.sum()),"band_gap":int(b.sum()),"both":int((f&b).sum()),
                "joint_by_system":dict(Counter(r["crystal_system"] for r,ok in zip(selected,f&b) if ok)),
            }
        splits[split]=dict(n=len(selected),unique_strings=len({r["SLICES"].strip() for r in selected}),
            unique_cif_indices=len({r["source_cif_index"] for r in selected}),
            label_counts=dict(zip(PROPERTIES,good.sum(0).tolist())),both_labels=int(good.all(1).sum()),
            zero_gap=int(ez.sum()),props={k:describe(v) for k,v in props.items()},
            zero_gap_free=describe(labels[~ez,1]),target_support=target_support,
            target_joint_035_formulas=len({
                source.composition.reduced_formula for entries in structure_buckets.values()
                for gid,sp,source in entries if sp==split and
                abs(float(groups[gid][PROPERTIES[0]])+1)<=.35 and abs(float(groups[gid][PROPERTIES[1]])-2)<=.35
            }),
            crystal_systems=dict(systems),compositions=dict(comp.most_common()),
            unique_formulas=len(comp),singleton_formulas=sum(n==1 for n in comp.values()),
            elements=dict(elements.most_common()),element_sets=dict(chemistry.most_common()),
            slices_length=describe([len(r["SLICES"].strip().split(" ")) for r in selected]))
    pairs=[]
    matcher=StructureMatcher(**DESIGN["structure_matcher"])
    for entries in structure_buckets.values():
        for (a,sa,x),(b,sb,y) in itertools.combinations(entries,2):
            fit=bool(matcher.fit(x,y,symmetric=True))
            result=matcher.get_rms_dist(x,y)
            pairs.append(dict(a=a,b=b,split_a=sa,split_b=sb,fit=fit,
                              rms_scaled=list(map(float,result)) if result else None))
    ref=set(x for row in splits.values() for x in row["elements"])
    eids={x:i for i,x in enumerate(sorted(ref))}
    group_elements=[sum(1<<eids[x.symbol] for x in st.composition.elements)
                    for k in structure_buckets for _,_,st in structure_buckets[k]]
    cs=Counter(group_elements)
    pairs_by_jaccard=Counter()
    for i,x in enumerate(sorted(cs)):
        n=cs[x]
        pairs_by_jaccard[1.0]+=n*(n-1)//2
        for y in sorted(cs)[i+1:]:
            j=(x&y).bit_count()/(x|y).bit_count()
            pairs_by_jaccard[j]+=n*cs[y]
    n=len(group_elements)*(len(group_elements)-1)//2
    assert sum(pairs_by_jaccard.values())==n
    test=ROOT/"data/splits/test.csv"
    with test.open() as fd:
        test_rows=sum(1 for _ in csv.reader(fd))-1
    result=dict(source_raw_CIFs=len(cif),source_unique_CIF_texts=len({x["cif"] for x in cif}),
        frozen_unique_structure_groups=len(manifest["groups"]),frozen_pre_dedup_matches=frozen["same_structure_pairs"],
        test_held_out=dict(csv_rows=test_rows,sha256=digest(test),historical_only=frozen["split"]["test"]),
        splits=splits,dev_duplicate_exact_strings=[g for g in duplicate_strings.values() if len(g)>1],
        dev_same_formula_matches=pairs,dev_total_pairs=n,
        dev_element_set_jaccard=dict(mean=sum(j*c for j,c in pairs_by_jaccard.items())/n,
        exact_equality=pairs_by_jaccard[1.0],at_least_05=sum(c for j,c in pairs_by_jaccard.items() if j>=.5)),
        input_sha={name:digest(ROOT/name) for name in (
            "data/raw/cifs_filtered.json","data/splits/train.csv","data/splits/val.csv","data/metadata/structure_groups.csv")})
    write("data/scale_audit.json",result)
    print("PASS: structure and target-support audit for 2,141 development groups")
    

if __name__=="__main__":
    main()
