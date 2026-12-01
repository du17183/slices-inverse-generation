"""Targeted graph repeats, geometry separation and group-safe splits without fitting."""
from collections import Counter,defaultdict
import gzip
import hashlib
import itertools
import json
import math

import numpy as np
from pymatgen.analysis.structure_matcher import ElementComparator,StructureMatcher
from pymatgen.core import Structure

from p20_common import OLD,OUT,graph_of,gkeys,jdump,old_orbits,read,rows,save,store
from p19_common import CIFS
from periodic_relation import check_witness,quotient_signature,relation


def interval(values):
    if not values:
        return [None,None]
    array=np.asarray(values,float)
    rng=np.random.default_rng(200731)
    draws=[]
    for _ in range(10):
        sampled=array[rng.integers(len(array),size=(1000,len(array)))].sum(axis=1)
        draws.extend(sampled[:,0]/sampled[:,1])
    return np.quantile(draws,[.025,.975]).tolist()


class Union:
    def __init__(self,ids):
        self.parent={i:i for i in ids}

    def find(self,i):
        j=i
        while self.parent[j]!=j:
            j=self.parent[j]
        while i!=j:
            src=self.parent[i]
            self.parent[i]=j
            i=src
        return j

    def join(self,x,y):
        a,b=sorted([self.find(x),self.find(y)])
        self.parent[b]=a


def matchers():
    def new(scale):
        return StructureMatcher(ltol=.05,stol=.10,angle_tol=2,primitive_cell=True,scale=scale,
                                attempt_supercell=False,comparator=ElementComparator())
    return new(False),new(True)


def geometry(a,b,relation_witness=None):
    ma,sc=matchers()
    first,second=(Structure.from_dict(x["encoding_cell"]) for x in (a,b))
    literal=bool(ma.fit(first,second))
    scalable=bool(sc.fit(first,second))
    standard=[x["standard_cell"]["lattice"] for x in (a,b)]
    out=dict(structure_a=a["structure_id"],structure_b=b["structure_id"],similarity="SAME_GEOMETRY" if literal else
       "SCALE_ONLY_AT_MATCHER_TOLERANCE" if scalable else "NON_EQUIVALENT_SHAPE_OR_SITES",
       species_matcher_no_scale=literal,species_matcher_scale=scalable,
       n_atoms_first=len(first),n_atoms_second=len(second),SGs=[a["sg"],b["sg"]],
       a_vol_per_atom=first.volume/len(first),b_vol_per_atom=second.volume/len(second),
       standardized_abc_A=[[d[k] for k in "abc"] for d in standard],
       standardized_angles_deg=[[d[k] for k in ("alpha","beta","gamma")] for d in standard],
       orbit_multiplicity_a=a["orbit_sizes"],orbit_multiplicity_b=b["orbit_sizes"],
       canonical_Wyckoff_a=a["label_profile"],canonical_Wyckoff_b=b["label_profile"],
       same_orbit_size=a["orbit_sizes"]==b["orbit_sizes"],fractional_site_RMS_A=None,energy_status="NO_MATCHED_ENERGY")
    if relation_witness:
        w=relation_witness
        p=w["mapping"]
        if all(first[i].specie==second[j].specie for i,j in enumerate(p)):
            u=np.asarray(w["basis"])
            fit=(second.frac_coords[p]+np.asarray(w["gauge"])) @ np.linalg.inv(u)
            x=first.frac_coords
            delta=fit-x
            reduced=delta-delta[0]
            residuals=np.array([first.lattice.get_distance_and_image(x[i],fit[i]-delta[0])[0] for i in range(len(x))])
            out.update(fractional_site_RMS_A=float(np.sqrt(np.mean(residuals**2))),
                       rms_fractional_components=float(np.sqrt(np.mean(((reduced+.5)%1-.5)**2))),
                       aligned_gram_change=float(np.linalg.norm(EMAIL_REDACTED_tensor@u.T-first.lattice.metric_tensor)/
                                                  np.linalg.norm(first.lattice.metric_tensor)))
    return out


def candidate_blocks(data):
    by=defaultdict(list)
    comp=defaultdict(list)
    reduced=defaultdict(list)
    keys={}
    for d in data:
        key=d["structure_id"]
        g=graph_of(d,False)
        composition=tuple(tuple(x) for x in d["composition"])
        fact=math.gcd(*(n for _,n in composition))
        recipe=tuple((s,n//fact) for s,n in composition)
        comp[composition].append(d)
        reduced[recipe].append(d)
        coarse=(quotient_signature(g),d["voltage_index"])
        by[coarse].append(key)
        keys[key]=coarse
    return by,comp,reduced,keys


def old_union(data):
    ids={d["structure_id"] for d in data}
    union=Union(ids)
    seen=0
    for r in read(OLD/"orbit_witness_log.json")["bare"]:
        if r["status"]=="EQUIVALENT":
            union.join(r["a"],r["b"])
            seen+=1
    return union,seen


def signatures(by):
    n={k:k for group in by.values() for k in group}
    for group in by.values():
        if len(group)>1:
            rid=min(group)
            n.update({x:rid for x in group})
    return n


def allocate(buckets):
    n=sum(map(len,buckets.values()))
    target={"train":.8*n,"validation":.1*n,"test":.1*n}
    chosen={}
    took=Counter()
    for ids in sorted(buckets.values(),key=lambda g:(-len(g),hashlib.sha256(min(g).encode()).hexdigest())):
        fold=max(target,key=lambda v:target[v]-took[v])
        chosen.update({i:fold for i in ids})
        took[fold]+=len(ids)
    return chosen,took


def targeted(comp,keys,union):
    notes=[]
    details={}
    for list_ in comp.values():
        if len(list_)<2:
            continue
        for a,b in itertools.combinations(list_,2):
            x,y=a["structure_id"],b["structure_id"]
            label=dict(a=x,b=y,SG_A=a["sg"],SG_B=b["sg"],same_SG=a["sg"]==b["sg"],
                       n_nodes_a=a["n_encoded"],n_nodes_b=b["n_encoded"],n_edges_a=a["n_edges"],n_edges_b=b["n_edges"])
            if keys[x]!=keys[y]:
                label.update(status="DIFFERENT_INVARIANT_SIGNATURE")
                notes.append(label)
                continue
            ga,gb=graph_of(a,False),graph_of(b,False)
            state,proof=relation(ga,gb,budget=100000,seconds=8.)
            label.update(status=state)
            if state=="EQUIVALENT":
                assert check_witness(ga,gb,proof["mapping"],proof["basis"],proof["gauge"])
                union.join(x,y)
                tone,colored=relation(graph_of(a),graph_of(b),budget=100000,seconds=8.)
                label.update(site_colored_status=tone,witness=jdump(proof),colored_witness=jdump(colored) if colored else None)
                details[x,y]=(tone,colored or proof)
            notes.append(label)
    return notes,details


def condition_groups(data,uf):
    methods={v:defaultdict(list) for v in ("G","GZ","GZC","GZS")}
    for row in data:
        label=uf.find(row["structure_id"])
        z=tuple(tuple(x) for x in row["composition"])
        methods["G"][label].append(row)
        methods["GZ"][label,z].append(row)
        methods["GZC"][label,z,row["crystal_system"]].append(row)
        methods["GZS"][label,z,row["sg"]].append(row)
    return methods


def profiles(rows):
    m=Counter(tuple(d["orbit_sizes"]) for d in rows)
    letters={jdump(d["label_profile"]) for d in rows}
    return m,letters


def repeated_profiles(groups,folds):
    n=Counter()
    scope=defaultdict(list)
    for ix,(key,list_) in enumerate(groups.items()):
        profile,labels=profiles(list_)
        support=len(list_)
        ent=-sum((k/support)*math.log2(k/support) for k in profile.values())
        same={folds[d["structure_id"]] for d in list_}
        assert len(same)==1
        out=dict(group_index=ix,new_split=next(iter(same)),n_input_members=support,original_ids=jdump([x["structure_id"] for x in list_]),
           n_orbit_size_patterns=len(profile),empirical_orbit_pattern_distribution=jdump([dict(orbit_pattern=k,count=v,p=v/support) for k,v in profile.items()]),
           n_Wyckoff_profiles=len(labels),entropy_bits=ent,conditional_evidence="SINGLETON" if support==1 else "REPEATED",
           group_key=jdump(key),crystal_system=jdump(sorted({d["crystal_system"] for d in list_})),
           exact_space_group=jdump(sorted({d["sg"] for d in list_})))
        n["groups"]+=1
        if support>1:
            n["repeated_groups"]+=1
            n["repeated_members"]+=support
            n["ambiguous_orbit_groups"]+=int(len(profile)>1)
            n["ambiguous_members"]+=support if len(profile)>1 else 0
            scope["repeated"].append((0 if len(profile)>1 else support,support))
        out["all_observed_multiplicities_unique"]=len(profile)==1
        scope["all"].append((0 if len(profile)>1 else support,support))
        yield out,n,scope


def audit_geometry(groups,details):
    evidence=[]
    multi={}
    for mode in ("GZ","GZS"):
        counts=Counter()
        for index,(key,values) in enumerate(groups[mode].items()):
            ids=[r["structure_id"] for r in values]
            uf=Union(ids)
            ambiguous=0
            pairs=0
            for a,b in itertools.combinations(values,2):
                x,y=a["structure_id"],b["structure_id"]
                proof=details.get((x,y),details.get((y,x),("UNKNOWN",None)))
                # candidate ordering in the composition bucket and graph groups is identical
                d=geometry(a,b,proof[1] if (x,y) in details else None)
                d.update(input_condition=mode,group_index=index,site_colored_graph_status=proof[0])
                pairs+=1
                if d["similarity"]=="SAME_GEOMETRY":
                    uf.join(x,y)
                else:
                    ambiguous+=1
                evidence.append(d)
            n=len({uf.find(k) for k in ids})
            p,letters=profiles(values)
            volumes=[r["encoding_cell"]["lattice"]["volume"]/r["n_encoded"] for r in values]
            abc=np.array([[r["standard_cell"]["lattice"][k] for k in "abc"] for r in values])
            angles=np.array([[r["standard_cell"]["lattice"][k] for k in ("alpha","beta","gamma")] for r in values])
            counts["groups"]+=1
            counts["repeated_groups"]+=int(len(ids)>1)
            counts["observed_multiple_geometry_groups"]+=int(n>1)
            yield dict(condition=mode,group_index=index,member_ids=jdump(ids),n_members=len(ids),n_comparison_pairs=pairs,
                observed_geometry_count=n,observed_orbit_multiplicity_patterns=len(p),
                observed_Wyckoff_profiles=len(letters),vol_per_atom_min=min(volumes),vol_per_atom_max=max(volumes),
                abc_range_A=jdump([abc.min(axis=0),abc.max(axis=0)]),
                angle_ranges_deg=jdump([angles.min(axis=0),angles.max(axis=0)]),
                energy_comparison_status="NO_MATCHED_ENERGY",evidence="REPEATED" if len(ids)>1 else "SINGLETON"),evidence,multi
        multi[mode]=dict(counts)


def main():
    full=old_orbits()
    data=[r for r in full if r["status"]=="PASS" and r["complete_view"]]
    ids={r["structure_id"]:r for r in data}
    uf,seen=old_union(data)
    broad,comp,reduced,keys=candidate_blocks(data)
    notes,details=targeted(comp,keys,uf)
    fold,nfold=allocate(broad)
    candidates=[]
    for g in reduced.values():
        for a,b in itertools.combinations(g,2):
            if a["n_encoded"]!=b["n_encoded"]:
                candidates.append(dict(a=a["structure_id"],b=b["structure_id"],n_a=a["n_encoded"],n_b=b["n_encoded"],
                                       sgs=[a["sg"],b["sg"]],status="UNSUPPORTED_UNPROVEN_INTEGER_LIFT"))
    groupings=condition_groups(data,uf)
    group_rows=[]
    slots=signatures(broad)
    for r in full:
        key=r["structure_id"]
        qualified=key in ids
        group_rows.append(dict(structure_id=key,cif_index=r["cif_index"],cif_sha256=r["cif_sha256"],
            prior_split=r["split"],new_split=fold.get(key,"unsupported"),G_cluster=uf.find(key) if qualified else None,
            isolation_bucket=slots.get(key),sg=r.get("sg"),encoded_sg=r.get("encoded_sg"),crystal_system=r.get("crystal_system"),
            n_encoded=r.get("n_encoded"),n_standard=r.get("n_standard"),n_edges=r.get("n_edges"),
            composition=jdump(r["composition"]),compare_ready=qualified))
    source=json.loads(CIFS.read_text())
    with gzip.open(OUT/"source_cifs.jsonl.gz","xt") as f:
        for row in full:
            f.write(jdump(dict(id=row["structure_id"],source_index=row["cif_index"],source_sha=row["cif_sha256"],
                              upstream="SLICES@94ef8e079b69c37138159805e3c701b8df87a5d7",original_CIF=source[row["cif_index"]]["cif"]))+"\n")
    store(OUT/"periodic_graph_groups.csv",group_rows)
    store(OUT/"targeted_GZ_pair_search.csv",notes)
    store(OUT/"nonunimodular_candidates.csv",candidates or [{"status":"NO_UNEQUAL_SIZE_CANDIDATE"}])
    orbit_rows=[]
    stats={}
    for name,elements in groupings.items():
        state={}
        for row,count,scope in repeated_profiles(elements,fold):
            orbit_rows.append(dict(input_condition=name,**row))
            state["real"]={key:count[key] for key in ("groups","repeated_groups","repeated_members","ambiguous_orbit_groups","ambiguous_members")}
            stats_needed=scope
        state["all_cluster_ci"]=interval(stats_needed["all"])
        state["repeated_cluster_ci"]=interval(stats_needed["repeated"])
        state["test_repeats"]=sum(row["n_input_members"] for row in orbit_rows if row["new_split"]=="test" and
                                  row["input_condition"]==name and row["n_input_members"]>1)
        stats[name]=state
    store(OUT/"orbit_multiplicity.csv",orbit_rows)
    labels=[]
    for r in full:
        labels.append(dict(structure_id=r["structure_id"],sg=r["sg"],encoder_map=jdump(r["original_to_encoder"]),
                    orbit=jdump(r["encoding_symmetry"]["orbits"]),normalized=jdump(r["label_profile"]),
                    cell_mapping=jdump(r["encoding_symmetry"]["original_to_standard"])))
    store(OUT/"orbit_labels.csv",labels)
    result=[]
    for row,pairs,geometry_counts in audit_geometry(groupings,details):
        result.append(row)
    store(OUT/"geometry_multiplicity.csv",result)
    store(OUT/"real_geometry_pair_diagnostics.csv",pairs or [{"status":"NO_REPEATED_PAIR"}])
    root=OUT/"multimodal_geometry_examples"
    root.mkdir()
    reals={}
    for i,q in enumerate(pairs):
        if q["input_condition"]!="GZ" or q["similarity"]=="SAME_GEOMETRY":
            continue
        root_example=root/("real_GZ_"+str(i))
        root_example.mkdir()
        for side in ("a","b"):
            row=ids[q["structure_"+side]]
            (root_example/(side+".cif")).write_text(source[row["cif_index"]]["cif"])
        save(root_example/"evidence.json",q)
        reals[root_example.name]=q
    save(OUT/"B_summary.json",dict(total=len(full),comparable=len(data),split=nfold,bucket_count=len(broad),
        old_equivalence_witnesses=seen,unmatched_size_pairs=len(candidates),target_screen=Counter(n["status"] for n in notes),
        same_SG_screen=Counter(n["status"] for n in notes if n["same_SG"]),conditions=stats,geometry=geometry_counts,
        example_list=reals,full_admission=geometry_counts.get("GZS",{}).get("observed_multiple_geometry_groups",0)>=30))
    print("P2.0 B",len(data),nfold,geometry_counts,"GZS pool",Counter(n["status"] for n in notes if n["same_SG"]),flush=True)


if __name__=="__main__":
    main()
