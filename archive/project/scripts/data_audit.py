"""Recheck source crystal equivalence and freeze the existing grouped development split."""
import csv
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"))
from dataset import SliceDataset


def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def summarize(values):
    return dict(zip(("min","p10","median","p90","max"),map(float,np.quantile(values,[0,.1,.5,.9,1]))))


def main():
    raw=json.loads((ROOT/"data/raw/cifs_filtered.json").read_text())
    m=json.loads((ROOT/"data/splits/split_manifest_v2.json").read_text())
    buckets=defaultdict(list)
    source_rows={s:read(f"data/raw/{s}_data.csv") for s in ("train","val")}
    elements=Counter()
    for i,row in enumerate(raw):
        st=Structure.from_str(row["cif"],fmt="cif")
        elements.update(st.composition.elements[j].symbol for j in range(len(st.composition.elements)))
        buckets[st.composition.reduced_formula].append((i,st))
    gm={i:(f"cif_{g['representative']:04d}",g["split"]) for g in m["groups"] for i in g["group_members"]}
    assert set(gm)==set(range(len(raw)))
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    comparisons=0
    matched=[]
    for b in buckets.values():
        for (i,s),(j,t) in combinations(b,2):
            comparisons+=1
            if matcher.fit(s,t):
                assert gm[i]==gm[j],f"Equivalent structures crossed groups {i,j}"
                matched.append(sorted((i,j)))
    assert sorted(matched)==sorted(m["matching_structure_pairs"])
    assert len({r["cif"] for r in raw})==len(raw)
    held={}
    samples=[]
    same_string=defaultdict(set)
    vocabulary=set(m["vocab"])
    all_data=[]
    mapping=[]
    for name in ("train","val","test"):
        ds=read(f"data/splits/{name}.csv")
        groups=[g for g in m["groups"] if g["split"]==name]
        assert len(groups)==len(ds)==m["per_split"][name]
        target=[[float(r["formation_energy_per_atom"]),float(r["band_gap"])] for r in ds]
        source=SliceDataset(None,[r["SLICES"] for r in ds],list(vocabulary),m["block_size"],
                            target,[r["crystal_system"] for r in ds])
        positions={tuple(source_rows[s][i][k] for k in ("SLICES","formation_energy_per_atom","band_gap","crystal_system")):g
                   for g in groups for cid,s,i in g["original_alias_rows"] if cid==g["representative"]}
        lengths=[]
        for idx,(r,p) in enumerate(zip(ds,target)):
            assert all(math.isfinite(v) for v in p)
            key=tuple(r[k] for k in ("SLICES","formation_energy_per_atom","band_gap","crystal_system"))
            g=positions[key]
            seq=r["SLICES"].strip().split(" ")
            lengths.append(len(seq))
            assert 1<=len(seq)<m["block_size"] and set(seq)<=vocabulary
            same_string[r["SLICES"].strip()].add(name)
            mapping.append((name,idx,g["representative"],f"cif_{g['representative']:04d}"))
            all_data.append((name,idx,seq,p,r["crystal_system"],source))
        held[name]=dict(n=len(ds),tokens=summarize(lengths),zero_gap=sum(p[1]==0 for p in target),
                        eform=summarize([p[0] for p in target]),gap=summarize([p[1] for p in target]),
                        crystal_counts=dict(Counter(r["crystal_system"] for r in ds)))
    assert not any(len(v)>1 for v in same_string.values())
    for name,idx,seq,p,sym,source in random.Random(2601122).sample(all_data,100):
        x,y,z,c=source[idx]
        assert x[0].item()==source.stoi[">"] and y[len(seq)].item()==source.stoi["<"]
        assert [source.itos[x] for x in y[:len(seq)].tolist()]==seq
        assert all(x==source.stoi["<"] for x in y[len(seq):].tolist())
        assert np.allclose(z.numpy(),p) and source.decode_crystal_system(c)==sym
        samples.append(dict(split=name,index=idx,tokens=len(seq)))
    with (ROOT/"data/metadata/structure_groups.csv").open("x") as f:
        w=csv.writer(f); w.writerow(("split","row","source_cif_index","group_id")); w.writerows(mapping)
    report=dict(raw_CIFs=len(raw),unique_raw_CIF_texts=len({r["cif"] for r in raw}),
                grouped_structures=len(m["groups"]),composition_candidate_pairs=comparisons,
                same_structure_pairs=matched,old_split_cross_pairs=m["old_split_cross_matches"],
                equivalent_group_cross_pairs=0,missing_labels=0,failed_cifs=0,
                unique_strings=len(same_string),element_counts=dict(elements),element_count=len(elements),
                vocab=len(vocabulary),context=m["block_size"],overlap_checked=True,split=held,
                data_gate="PASS",sampled_100=samples)
    (ROOT/"data/metadata/dataset_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print({k:report[k] for k in ("raw_CIFs","grouped_structures","composition_candidate_pairs","same_structure_pairs","vocab","element_count","data_gate")})


if __name__=="__main__":
    main()
