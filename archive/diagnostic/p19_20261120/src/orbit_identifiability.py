"""Cluster proven periodic graph inputs and audit empirical orbit ambiguity."""
from collections import Counter,defaultdict
import csv
import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np
import spglib
from pymatgen.analysis.structure_matcher import ElementComparator,StructureMatcher
from pymatgen.core import Structure

from orbit_dataset import typed
from p19_common import CIFS, OUT, ROOT, graph_of, jdump, save, store
from periodic_relation import check_witness, quotient_signature, relation

CONDITIONS=("A0","A1","A2","A3","A3-site")


def records():
    with gzip.open(OUT/"orbit_dataset.jsonl.gz","rt") as f:
        return [json.loads(l) for l in f]


def orbit_key(row):
    return tuple(row["orbit_sizes"])


def element_orbit(row):
    groups=row["encoding_symmetry"]["crystallographic_groups"]
    return tuple(sorted((o["element"],o["multiplicity"]) for o in groups))


def cluster(rows,colored):
    buckets=defaultdict(list)
    groups=[]
    evidence=[]
    statuses=Counter()
    for ix,row in enumerate(rows):
        g=graph_of(row,colored)
        signature=(quotient_signature(g),row["voltage_index"])
        prior=buckets[signature]
        matched=False
        for k in prior:
            target,ref,indices=groups[k]
            status,w=relation(target,g,seconds=2.,
                              rank_hint=[(ref["periodic_rank"],ref["voltage_index"]),(row["periodic_rank"],row["voltage_index"])])
            statuses[status]+=1
            if status.startswith("INCONCLUSIVE"):
                evidence.append(dict(a=ref["structure_id"],b=row["structure_id"],status=status))
            elif status=="EQUIVALENT":
                indices.append(row)
                evidence.append(dict(a=ref["structure_id"],b=row["structure_id"],status=status,witness=w))
                matched=True
                break
        if not matched:
            prior.append(len(groups))
            groups.append((g,row,[row]))
        if ix in (499,999,1499,1999):
            print("cluster","colored" if colored else "bare",ix+1,len(groups),statuses,flush=True)
    return [g[-1] for g in groups],evidence,statuses


def cond_key(row,condition):
    comp=tuple(tuple(x) for x in row["composition"])
    if condition=="A0":
        return ()
    if condition=="A1":
        return (comp,)
    if condition=="A2":
        return comp,row["crystal_system"]
    return comp,row["sg"]


def split_groups(graph_groups,condition):
    for raw in graph_groups:
        bins=defaultdict(list)
        for row in raw:
            bins[cond_key(row,condition)].append(row)
        yield from bins.values()


def interval(values):
    if not values:
        return [None,None]
    rng=np.random.default_rng(190319)
    a=np.array(values,dtype=float)
    chunks=[]
    for _ in range(10):
        indexes=rng.integers(len(a),size=(1000,len(a)))
        sampled=a[indexes].sum(axis=1)
        chunks.extend(sampled[:,0]/sampled[:,1])
    return np.quantile(chunks,[.025,.975]).tolist()


def group_analysis(grouped,split,condition):
    rows=[]
    unique=0
    weighted=0
    member_n=ambiguous_repeated=0
    reliable_test=0
    raw_stats=[]
    for i,raw in enumerate(grouped):
        relevant=[r for r in raw if split=="all" or r["split"]==split]
        if not relevant:
            continue
        profiles=Counter(orbit_key(row) for row in relevant)
        elements=Counter(element_orbit(row) for row in relevant)
        labels={jdump(row.get("label_profile")) for row in relevant}
        status="UNIQUE_OBSERVED" if len(profiles)==1 else "AMBIGUOUS_MULTIPLICITY"
        entropy=-sum((count/len(relevant))*math.log2(count/len(relevant)) for count in profiles.values())
        unique+=len(profiles)==1
        n=len(relevant)
        weighted+=n if len(profiles)==1 else 0
        if n>1:
            member_n+=n
            ambiguous_repeated+=n if len(profiles)>1 else 0
            reliable_test+=sum(r["sg"]>1 and any(x>1 for x in r["orbit_sizes"]) for r in relevant)
        raw_stats.append((n if len(profiles)==1 else 0,n))
        sgs=sorted({x["sg"] for x in relevant})
        rows.append(dict(input_condition=condition,analysis_split=split,family_id=f"{condition}-{i:04}",
                         n_structures=n,member_ids=jdump([x["structure_id"] for x in relevant]),status=status,
                         composition_profiles=len({jdump(x["composition"]) for x in relevant}),
                         space_groups=jdump(sgs),physical_multiplicity_count=len(profiles),
                         element_orbit_profile_count=len(elements),std_Wyckoff_profile_count=len(labels),
                         orbit_count_values=jdump(sorted({len(k) for k in profiles})),
                         orbit_occupancy_profiles=jdump([list(x) for x in profiles]),entropy_empirical_bits=entropy))
    return rows,dict(classes=len(rows),singleton_classes=sum(r["n_structures"]==1 for r in rows),
                     input_cases=sum(r["n_structures"] for r in rows),unique_classes=unique,
                     cases_in_repeated_input=member_n,ambiguous_repeated_cases=ambiguous_repeated,
                     repeated_nontrivial_cases=reliable_test,unique_case_rate=weighted/sum(r["n_structures"] for r in rows) if rows else None,
                     unique_case_ci=interval(raw_stats),
                     repeated_case_unique_rate=1-ambiguous_repeated/member_n if member_n else None)


def multiplicity_at(s,tol):
    ds=spglib.get_symmetry_dataset(typed(s),symprec=tol,angle_tolerance=5.)
    if ds is None:
        return None
    return int(ds.number),tuple(sorted(Counter(ds.crystallographic_orbits).values()))


def physical_counterexamples(groups,base_colored,folder):
    source=json.loads(CIFS.read_text())
    result=[]
    possible=[]
    matcher=StructureMatcher(ltol=.05,stol=.1,angle_tol=2, primitive_cell=True,scale=False,
                             attempt_supercell=False,comparator=ElementComparator())
    for family in groups:
        buckets=defaultdict(list)
        for r in family:
            buckets[orbit_key(r)].append(r)
        if len(buckets)<2:
            continue
        for left,right in itertools.combinations(buckets.values(),2):
            located=False
            for a,b in itertools.product(left[:5],right[:5]):
                ga,gb=graph_of(a,True),graph_of(b,True)
                if sorted(ga.symbols)!=sorted(gb.symbols):
                    continue
                verdict,w=relation(ga,gb,seconds=3.)
                note=dict(a=a["structure_id"],b=b["structure_id"],sg=a["sg"],
                          orbit_a=a["orbit_sizes"],orbit_b=b["orbit_sizes"],site_colored=verdict)
                possible.append(note)
                if verdict!="EQUIVALENT":
                    continue
                s1=Structure.from_dict(a["encoding_cell"])
                s2=Structure.from_dict(b["encoding_cell"])
                if matcher.fit(s1,s2):
                    note["counterexample_status"]="CELL_MATCH_SKIPPED"
                    continue
                first=[multiplicity_at(s1,t) for t in (.005,.01,.02,.05)]
                second=[multiplicity_at(s2,t) for t in (.005,.01,.02,.05)]
                note.update(symmetry_A=first,symmetry_B=second)
                if any(x!=first[1] for x in first[:3]) or any(x!=second[1] for x in second[:3]):
                    note["counterexample_status"]="TOLERANCE_SENSITIVE"
                    continue
                assert a["sg"]==b["sg"] and first[1]!=second[1] and check_witness(ga,gb,w["mapping"],w["basis"],w["gauge"])
                tag=f"{a['structure_id']}_vs_{b['structure_id']}"
                path=folder/tag
                path.mkdir()
                (path/"first_original.cif").write_text(source[a["cif_index"]]["cif"])
                (path/"second_original.cif").write_text(source[b["cif_index"]]["cif"])
                save(path/"witness.json",dict(**note,witness=w,first_graph=a["text"],second_graph=b["text"],
                    first_cell=a["encoding_cell"],second_cell=b["encoding_cell"],structure_match=False))
                note.update(counterexample_status="CERTIFIED",evidence=tag)
                result.append(note)
                located=True
                break
            if len(result)>=10:
                return result,possible
    return result,possible


def main():
    data=records()
    valid=[r for r in data if r["status"]=="PASS" and r["complete_view"]]
    print("valid comparable graphs",len(valid),flush=True)
    bare,eb,sb=cluster(valid,False)
    # The stronger site-colored groups are found within already witnessed bare classes.
    colored=[]
    ec=[]
    sc=Counter()
    for rows in bare:
        classes,ev,counts=cluster(rows,True)
        colored.extend(classes)
        ec.extend(ev)
        sc.update(counts)
    groups={c:list(split_groups(colored if c=="A3-site" else bare,c)) for c in CONDITIONS}
    summaries={}
    all_rows=[]
    for c,group in groups.items():
        summaries[c]={}
        for split in ("all","train","val","test"):
            rows,scoped=group_analysis(group,split,c)
            summaries[c][split]=scoped
            all_rows.extend(rows)
    folder=OUT/"orbit_counterexamples"
    folder.mkdir()
    examples,screen=physical_counterexamples(groups["A3"],colored,folder)
    if not examples:
        save(folder/"no_certified_counterexample.json",dict(screened=screen,
             scope="Frozen archive and bounded colored equality. Absence here does not establish injectivity."))
    save(OUT/"orbit_mapping_examples.json",dict(positive=examples,screened=screen,
         representative_equivalence_proofs=(eb+ec)[:30],original_to_encoder_examples=[
             {"structure_id":r["structure_id"],"raw_n":r["n_original"],"encoded_n":r["n_encoded"],
              "map":r["original_to_encoder"]} for r in valid if r["n_original"]!=r["n_encoded"]][:12]))
    save(OUT/"orbit_witness_log.json",dict(bare=eb,site_colored=ec))
    maps=[]
    for row in data:
        if row["status"]=="PASS":
            maps.append(dict(structure_id=row["structure_id"],split=row["split"],sg=row["sg"],encoded_sg=row["encoded_sg"],
                 system=row["crystal_system"],n_original=row["n_original"],n_encoded=row["n_encoded"],n_standard=row["n_standard"],
                 n_edges=row["n_edges"],edge_density=row["n_edges"]/row["n_encoded"],elements=jdump(row["composition"]),
                 orbit_count=len(row["orbit_sizes"]),orbit_sizes=jdump(row["orbit_sizes"]),
                 raw_to_encoder_status=row["original_to_encoder"]["status"],full_comparison=row["complete_view"]))
    store(OUT/"orbit_structure_index.csv",maps)
    store(OUT/"orbit_ambiguity.csv",all_rows)
    breakdown=defaultdict(list)
    for group in groups["A3"]:
        diff=len({orbit_key(r) for r in group})>1
        for r in group:
            n=r["n_encoded"]
            edges=r["n_edges"]
            pairs=[("crystal_system",r["crystal_system"]),("space_group",str(r["sg"])),
                   ("atom_count","1-10" if n<=10 else "11+"),("periodic_edge_count","1-30" if edges<=30 else "31+"),
                   ("edge_density","<=3" if edges/n<=3 else ">3")]
            pairs.extend(("element",s) for s,k in r["composition"])
            for k,v in pairs:
                breakdown[k,v].append((group[0]["structure_id"],diff))
    annotations=[]
    for (k,v),events in sorted(breakdown.items()):
        counts=defaultdict(list)
        for group,x in events:
            counts[group].append(x)
        tuples=[(sum(vec),len(vec)) for vec in counts.values()]
        ci=interval(tuples)
        annotations.append(dict(factor=k,value=v,n=len(events),n_input_clusters=len(counts),
                                ambiguous=sum(x for _,x in events),fraction=sum(x for _,x in events)/len(events),
                                lo=ci[0],hi=ci[1]))
    store(OUT/"orbit_ambiguity_strata.csv",annotations)
    overview=dict(n_total=len(data),n_labeled=sum(r["status"]=="PASS" for r in data),n_comparable=len(valid),
                  comparable_splits=Counter(r["split"] for r in valid),raw_to_encoder=Counter(r["original_to_encoder"]["status"] for r in valid),
                  reduced=sum(r["n_original"]!=r["n_encoded"] for r in valid),native_prefix_diff=sum(r["sg"]!=r["encoded_sg"] for r in valid),
                  loose_symmetry_change=sum(r["sg"]!=r["loose_sg"] for r in valid),
                  bare_search=sb,colored_search=sc,conditions=summaries,counterexamples=examples,screened_examples=len(screen))
    t=summaries["A3"]["test"]
    overview["admitted"]=bool(t["repeated_nontrivial_cases"]>=50 and t["unique_case_ci"][0]>=.90 and not examples)
    save(OUT/"orbit_identifiability_summary.json",overview)
    print("known witnesses",len(examples),"test",t,"admitted",overview["admitted"],flush=True)


if __name__=="__main__":
    main()
