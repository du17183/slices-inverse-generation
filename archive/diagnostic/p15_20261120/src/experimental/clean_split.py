"""Structure-level de-duplication, train-only tokenizer and frozen 80:10:10 assignment."""
import argparse
import csv
import hashlib
import json
import warnings
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Composition, Structure
from slices.core import SLICES


def label(row):
    return tuple(round(float(row[name]),8) for name in ("formation_energy_per_atom","band_gap"))


def comp(st):
    return st.composition.element_composition.reduced_formula


def rank(i, purpose):
    return hashlib.sha256(f"SL-MGPT-P15-split-v2:{purpose}:{i}".encode()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--parent",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    data=a.parent/"upstream/MatterGPT/0_dataset"
    cifs=json.loads((data/"cifs_filtered.json").read_text())
    csv_by_label=defaultdict(list)
    for split in ("train","val"):
        with (data/f"{split}_data.csv").open() as f:
            for index,x in enumerate(csv.DictReader(f)):
                csv_by_label[label(x)].append((split,index,x))
    parser=SLICES(relax_model="none")
    ids_by_label=defaultdict(list)
    for i,x in enumerate(cifs):
        ids_by_label[label(x)].append(i)
    compositions=defaultdict(list)
    rows={}
    st_map={}
    original_matcher=StructureMatcher(.2,.3,5,primitive_cell=True,scale=True,
                                      attempt_supercell=False,comparator=ElementComparator())
    equivalent_matches=[]
    cifs_seen={}
    exact_cif=[]
    graph=nx.Graph()
    graph.add_nodes_from(range(len(cifs)))
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("once")
        for i,item in enumerate(cifs):
            st=Structure.from_str(item["cif"],fmt="cif")
            st_map[i]=st
            name=comp(st)
            compositions[name].append(i)
            exact=hashlib.sha256(item["cif"].encode()).hexdigest()
            if exact in cifs_seen:
                exact_cif.append((i,cifs_seen[exact]))
            cifs_seen[exact]=i
        for key, ids in ids_by_label.items():
            partners=csv_by_label[key]
            if len(ids)!=len(partners):
                raise ValueError("label pair multiplicity conflict")
            if len(ids)==1:
                cid=ids[0]
                rows[cid]=partners[0]
            else:
                by_comp=defaultdict(list)
                for split, index,x in partners:
                    parser.from_SLICES(x["SLICES"],4,fix_duplicate_edge=False)
                    name=Composition(Counter(parser.atom_symbols)).reduced_formula
                    by_comp[name].append((split,index,x))
                for cid in ids:
                    name=comp(st_map[cid])
                    candidates=by_comp[name]
                    if len(candidates)!=1:
                        raise ValueError(f"ambiguous CIF↔SLICES identity {cid}, {name}")
                    rows[cid]=candidates.pop()
        total=0
        for group in compositions.values():
            for i,j in combinations(group,2):
                total+=1
                if original_matcher.fit(st_map[i],st_map[j]):
                    graph.add_edge(i,j)
                    equivalent_matches.append((i,j))
        # Explicit validation of deterministic index reordering and primitive conversion.
        special=sorted(st_map,key=lambda i:rank(i,"invariance"))[:12]
        tests=[]
        for i in special:
            st=st_map[i]
            permuted=Structure.from_sites(list(reversed(list(st))))
            primitive=st.get_primitive_structure()
            tests.append(dict(cif_index=i,reversed_sites_match=bool(original_matcher.fit(st,permuted)),
                              primitive_match=bool(original_matcher.fit(st,primitive))))
    groups=sorted((sorted(g) for g in nx.connected_components(graph)),key=lambda g:g[0])
    reps={g[0]:g for g in groups}
    assert len(rows)==len(cifs)
    # Freeze train eligibility using token coverage without reading any model scores.
    tokens={i:set(rows[i][2]["SLICES"].strip().split(" ")) for i in reps}
    token_cover=defaultdict(set)
    for i,ts in tokens.items():
        for t in ts:
            token_cover[t].add(i)
    forced=set()
    for token, covered in sorted(token_cover.items(),key=lambda x:(len(x[1]),x[0])):
        if not (covered & forced):
            forced.add(min(covered,key=lambda i:rank(i,"vocabulary-cover")))
    assert len(forced)<int(.8*len(reps))
    ordered=sorted(set(reps)-forced,key=lambda i:rank(i,"split"))
    size_train=round(.8*len(reps))
    size_val=round(.1*len(reps))
    need=size_train-len(forced)
    splits=dict(train=sorted(forced|set(ordered[:need])),
                val=sorted(ordered[need:need+size_val]),test=sorted(ordered[need+size_val:]))
    lookup={i:split for split,idxs in splits.items() for i in idxs}
    full_vocab=set().union(*(tokens[i] for i in splits["train"]))
    for split,idxs in splits.items():
        with (a.out/f"{split}.csv").open("x",newline="") as f:
            keys=["SLICES","formation_energy_per_atom","band_gap","crystal_system"]
            w=csv.DictWriter(f,keys)
            w.writeheader()
            w.writerows({k:rows[i][2][k] for k in keys} for i in idxs)
        assert all(tokens[i]<=full_vocab for i in idxs)
    assert max(len(r[2]["SLICES"].strip().split(" ")) for r in rows.values())<=415
    manifest=dict(source_count=len(cifs),matching_composition_pairs=total,
                  full_exact_cif_pairs=exact_cif,matching_structure_pairs=equivalent_matches,
                  per_split={k:len(v) for k,v in splits.items()},vocab_forced_train_groups=len(forced),
                  overlap_checked=True,structure_basis_checks=tests,
                  vocab=sorted(full_vocab|{"<",">"}),block_size=415,
                  groups=[dict(group_members=g,representative=g[0],split=lookup[g[0]],
                               original_alias_rows=[(i,*rows[i][:2]) for i in g]) for g in groups],
                  old_split_cross_matches=[(i,j) for i,j in equivalent_matches if rows[i][0]!=rows[j][0]])
    assert sum(x["reversed_sites_match"] and x["primitive_match"] for x in tests)==len(tests)
    with (a.out/"split_manifest_v2.json").open("x") as f:
        json.dump(manifest,f,indent=2)
    print({k:v for k,v in manifest.items() if k not in ("groups","vocab")},flush=True)


if __name__=="__main__":
    main()
