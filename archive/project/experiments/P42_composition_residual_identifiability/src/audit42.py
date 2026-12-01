"""Provenance replay, composition keys and P26 structure equivalence."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import gcd
from time import monotonic
import warnings

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition,Element,Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from common42 import *
from geometry38 import profile

ALOCK = P27/"data_manifest/data_lock.json"
MAN = P26/"reports/P26_dataset_A_manifest.csv"
ORIGIN = ROOT/"repositories/SLICES/data/mp20"
MINI = ROOT/"repositories/SLICES-v4.0.2/MatterGPT/raw_mp20_dataset_mini.csv"
HISTFEAT = P41/"data/structural_plan_labels.csv"
CIFSRC = ROOT/"data/raw/cifs_filtered.json"
P38GEO = P38/"data/geometry_train.npz"
RECEIPT = P26/"data/development_to_mp20.csv"
CONTRACT = P26/"data/admission_contract.json"
DIFF_THRESHOLD = 1e-10
MATCH_OPTS = read(CONTRACT)["matcher"]
MATCH = StructureMatcher(**MATCH_OPTS)


def recorded(parent, f):
    rel=str(f.relative_to(parent))
    lines=(parent/"SHA256SUMS").read_text().splitlines()
    lookup={row.split(maxsplit=1)[1].removeprefix("./"):row.split(maxsplit=1)[0] for row in lines if row.strip()}
    assert rel in lookup, f
    return lookup[rel]


def verify():
    lock=read(ALOCK)
    hist=read(P40/"data/frozen_inputs.json")["shas"]
    files={str(f.relative_to(ROOT)):recorded(p,f) for p, fs in [
       (P26,[CONTRACT,RECEIPT,P26/"reports/P26_data_provenance.md",P26/"reports/P26_data_provenance.csv",
         P26/"reports/P26_dataset_reconstruction.md",P26/"reports/P26_property_distribution.md",
         P26/"reports/P26_bandgap_conflict_analysis.md",P26/"reports/P26_test_leakage_audit.md",
         P26/"reports/P26_pretraining_finetuning_design.md",P26/"reports/P26_decision.md"]),
       (P28,[P28/"reports/P28_property_predictor_audit.md"]),
       (P40,[P40/"reports/P40_condition_data_audit.md",P40/"reports/P40_counterfactual_condition_analysis.md"]),
       (P41,[HISTFEAT,P41/"reports/P41_coarse_label_audit.md",P41/"reports/P41_decision.md"])]
       for f in fs}
    files.update({str(MAN.relative_to(ROOT)):lock["p26_input_sha256"][str(MAN.relative_to(ROOT))]})
    for kind in ("train","val"):
        f=P27/f"data_manifest/A_{kind}.csv"
        files[str(f.relative_to(ROOT))]=lock["manifest_sha256"][f.name]
    files[str(P38GEO.relative_to(ROOT))]=hist[str(P38GEO.relative_to(ROOT))]
    registry={r["Local_Path"]:r["SHA256"] for r in csvrows(P26/"reports/P26_data_provenance.csv") if r["Local_Path"] and r["SHA256"]}
    for path in (CIFSRC,MINI,*(ORIGIN/f"{part}.csv" for part in ("train","val","test"))):
        key=str(path.relative_to(ROOT))
        files[key]=registry[key]
    for key,expected in files.items(): assert sha(ROOT/key)==expected,key
    dump(DATA/"frozen_sources_sha.json",files)
    return len(files)


def comp_key(s):
    quantities=s.composition.element_composition.get_el_amt_dict()
    assert all(float(n).is_integer() and n>0 for n in quantities.values())
    counts={key:int(n) for key,n in quantities.items()}
    d=gcd(*counts.values())
    reduced={k:v//d for k,v in sorted(counts.items())}
    return "|".join(f"{k}:{v}" for k,v in reduced.items()),Composition(reduced).reduced_formula, counts


def fixture(item):
    row,feat,cached=item
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st=Structure.from_str(row["CIF"],fmt="cif")
        assert st.is_ordered and st.volume>0
        c,f,cnts=comp_key(st)
        header=json.loads(feat["element_counts"])
        c2="|".join(f"{k}:{n//gcd(*header.values())}" for k,n in sorted(header.items()))
        assert c==c2,row["Group_ID"]
        if cached is None:
            rdf,_,volume,ang=profile(st)
            geo_src="recomputed_validation_P38"
        else:
            rdf,volume,ang=cached
            geo_src="frozen_P38_Train_cache"
        if int(row["Source_CIF_Index"]) % 79 == 0 and cached is not None:
            probe=profile(st)
            assert np.max(np.abs(np.r_[rdf,volume,ang]-np.r_[probe[0],probe[2],probe[3]]))<=1e-10
            geo_src="frozen_P38_Train_cache_recomputed_match"
        s25=st.get_primitive_structure(tolerance=.25).get_reduced_structure()
        abc=np.sort(np.asarray(s25.lattice.abc)/(s25.volume**(1./3.)))
        angles=np.sort(s25.lattice.angles)/180.
        try:
            a,b=[SpacegroupAnalyzer(st,symprec=p) for p in (.01,.10)]
            n1,n2=a.get_space_group_number(),b.get_space_group_number()
            stable=n1==n2 and a.get_crystal_system()==b.get_crystal_system()==row["Crystal_System"]
        except (ValueError,TypeError,RuntimeError,AttributeError):
            n1,n2,stable=None,None,False
        counts={k:int(v) for k,v in json.loads(feat["element_counts"]).items()}
        sys=row["Crystal_System"]
        n=int(feat["n"])
        e=int(feat["edge_raw"])
        topo=[e/n,int(feat["edge_unique"])/n,int(feat["edge_periodic_raw"])/max(e,1),
              int(feat["edge_periodic_unique"])/max(int(feat["edge_unique"]),1),int(feat["raw_self_loops"])/max(e,1),
              int(feat["periodic_parallel_pairs"])/n]
        ans=dict(group=row["Group_ID"],structure=row["Structure_ID"],split="train" if row["Split"]=="train" else "validation",
                 formula=f,original_formula=st.composition.formula,comp_key=c,elem_count=len(cnts),n_atoms=len(st),
                 element_counts=json.dumps(cnts,sort_keys=True),element_fraction=json.dumps({k:v/len(st) for k,v in cnts.items()},sort_keys=True),
                 n_node=n,length=int(feat["length"]),edge_n=e,periodic_edge_fraction=topo[2],topology=json.dumps(topo),
                 system=sys,space_group_001=n1,space_group_010=n2,space_group_reliable=bool(stable),
                 lattice=json.dumps([*abc,*angles]),geometry=json.dumps([*rdf,np.log(volume),*ang]),geometry_origin=geo_src,
                 eform=float(row["Formation_Energy_eV_per_atom"]),cif_sha=row["CIF_SHA256"],
                 slices_sha=ssha(" ".join(row["SLICES"].split())),source=row["Property_Source"],version=row["Dataset_Version"])
    return ans


def source_receipt(row, receipts, mini, mp, project):
    i=int(row["Source_CIF_Index"])
    a=receipts[i]
    initial=project[i]
    assert ssha(row["CIF"])==row["CIF_SHA256"]==ssha(initial["cif"])
    assert a["matched_MPID"]==row["Source_Material_IDs"]
    assert a["same_source_CIF_rows"]==row["MP20_source_rows"]
    assert a["two_way_matches"]=="1"
    candidates=[int(v.split(":")[1]) for v in a["candidate_mini_row_ids"].split("|")]
    keys=a["same_source_CIF_rows"].split("|")
    e=float(row["Formation_Energy_eV_per_atom"])
    energy=[float(initial["formation_energy_per_atom"])]
    raw=[]
    matches=set()
    for key in keys:
        _,part,j=key.split(":")
        item=mp[part][int(j)]
        mask=[m for m in candidates if mini[m]["material_id"]==item["material_id"]
              and ssha(mini[m]["cif"])==ssha(item["cif"])]
        assert len(mask)==1 and item["material_id"] in row["Source_Material_IDs"].split("|"),(row["Group_ID"],mask)
        matches.update(mask)
        energy.extend((float(item["formation_energy_per_atom"]),float(mini[mask[0]]["formation_energy_per_atom"])))
        raw.append(dict(path=str((ORIGIN/f"{part}.csv").relative_to(ROOT)),row=int(j),id=item["material_id"]))
    assert len(matches)==1,row["Group_ID"]
    ix=next(iter(matches))
    orig=mini[ix]
    provenance="SNAPSHOT_TRACEABLE" if all(abs(v-e)<=DIFF_THRESHOLD for v in energy) else "SOURCE_LABEL_CONFLICT"
    return dict(group=row["Group_ID"],structure=row["Structure_ID"],split=row["Split"],orig_id=row["Source_Material_IDs"],
       form_energy=e,source=row["Property_Source"],version=row["Dataset_Version"],cif_sha=row["CIF_SHA256"],
       source_cif_sha=ssha(orig["cif"]),slices_sha=ssha(" ".join(row["SLICES"].split())),project_cif_index=i,mini_zero_based_row=int(ix),
       mini_path=str(MINI.relative_to(ROOT)),source_rows=json.dumps(raw,sort_keys=True),classification=provenance,
       method=row["Calculation_Method"],task_id=a["method_task_ids"],correction="UNVERIFIED",
       energy_reference="UNVERIFIED",same_protocol=False,values_span=max(energy+[e])-min(energy+[e]))


def equivalence(rows, originals):
    by=defaultdict(list)
    for r in rows:by[r["comp_key"]].append(r)
    edges=[]
    conflicts=[]
    reps={}
    excluded=set()
    for forms in by.values():
        systems={r["group"]:r for r in forms}
        groups={k:{k} for k in systems}
        if len(forms)>1:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                st={k:Structure.from_str(originals[k]["CIF"],fmt="cif") for k in systems}
            for l,r in combinations(systems,2):
                try:
                    f,b=bool(MATCH.fit(st[l],st[r])),bool(MATCH.fit(st[r],st[l]))
                    tag="MATCH" if f and b else "ONE_DIRECTION" if f or b else "DISTINCT"
                    error=""
                except (ValueError,RuntimeError,ArithmeticError,IndexError,TypeError) as e:
                    tag="ERROR"
                    error=f"{type(e).__name__}: {e}"
                e1,e2=systems[l]["eform"],systems[r]["eform"]
                edges.append(dict(comp_key=forms[0]["comp_key"],left=l,right=r,match=tag,energy_difference=abs(e1-e2),error=error,
                                  splits=systems[l]["split"]+"|"+systems[r]["split"]))
                if tag=="MATCH":
                    connected=groups[l]|groups[r]
                    for x in connected:groups[x]=connected
                    if abs(e1-e2)>DIFF_THRESHOLD:
                        conflicts.append(dict(left=l,right=r,comp_key=forms[0]["comp_key"],
                                              cause="SAME_CRYSTAL_DIFFERENT_ENERGY",delta=abs(e1-e2)))
                        excluded.update((l,r))
                elif tag!="DISTINCT":
                    excluded.update((l,r))
                if systems[l]["slices_sha"]==systems[r]["slices_sha"] and abs(e1-e2)>DIFF_THRESHOLD:
                    conflicts.append(dict(left=l,right=r,comp_key=forms[0]["comp_key"],cause="SAME_SERIALIZATION_DIFFERENT_ENERGY",
                                          delta=abs(e1-e2)))
                    excluded.update((l,r))
        for k,gg in groups.items():
            if len({systems[g]["split"] for g in gg})>1 or excluded.intersection(gg):
                excluded.update(gg)
            reps[k]=min(gg)
    same_serial=defaultdict(list)
    for r in rows:same_serial[r["slices_sha"]].append(r)
    for members in same_serial.values():
        if len(members)>1 and len({m["comp_key"] for m in members})>1:
            groups=[x["group"] for x in members]
            excluded.update(groups)
            conflicts.append(dict(left=groups[0],right=groups[-1],comp_key="MULTIPLE",cause="SERIALIZATION_COMPOSITION_CONFLICT",delta=None))
    return reps,excluded,edges,conflicts


def cohort_summary(data,name,conflicts,orig_labels):
    out=[]
    by=defaultdict(list)
    for r in data:by[r["comp_key"]].append(r)
    pairs=[]
    for k,group in sorted(by.items()):
        y=np.array([r["eform"] for r in group])
        sources={(r["source"],r["version"]) for r in group}
        match_energy=[(a,b) for a,b in combinations(group,2)]
        for a,b in match_energy:
            pairs.append(dict(scope=name,comp_key=k,formula=a["formula"],left=a["group"],right=b["group"],
                 left_energy=a["eform"],right_energy=b["eform"],abs_delta=abs(a["eform"]-b["eform"]),
                 same_source=a["source"]==b["source"] and a["version"]==b["version"],
                 same_frozen_system=a["system"]==b["system"],same_protocol_verified=False))
        out.append(dict(scope=name,comp_key=k,formula=group[0]["formula"],independent_structures=len(group),groups="|".join(r["group"] for r in group),
               serialized_views=len({r["slices_sha"] for r in group}),label_records=orig_labels[k],unique_label_values=len(set(y)),
               source_count=len(sources),source_status="MATCHED_SNAPSHOT_METHOD_UNVERIFIED" if len(sources)==1 else "MULTI_SOURCE",
               systems=len({r["system"] for r in group}),reliable_space_groups=len({r["space_group_001"] for r in group if r["space_group_reliable"]}),
               node_counts=len(set(r["n_node"] for r in group)),mean=float(y.mean()),std=float(y.std()),
               variance=float(y.var()),span=float(np.ptp(y)),median_abs_deviation=float(np.median(abs(y-np.median(y)))),
               energy_order="|".join(f'{r["group"]}:{r["eform"]}' for r in sorted(group,key=lambda m:(m["eform"],m["group"])))))
    return out,pairs


def bootstrap_groups(values):
    arr=np.asarray(values,dtype=float)
    rng=np.random.default_rng(SEED)
    iq=rng.integers(len(arr),size=(10000,len(arr)))
    vals=arr[iq]
    return dict(n=len(arr),mean=float(arr.mean()),mean_ci=np.quantile(vals.mean(1),[.025,.975]).tolist(),
              median=float(np.median(arr)),median_ci=np.quantile(np.median(vals,axis=1),[.025,.975]).tolist(),
              minimum=float(arr.min()),maximum=float(arr.max()))


def stats(all_groups,all_pairs):
    output={}
    for mode in ("train","validation","train_plus_validation"):
        groups=[v for v in all_groups if v["scope"]==mode]
        repeating=[v for v in groups if v["independent_structures"]>=2]
        pairs=[v for v in all_pairs if v["scope"]==mode]
        hist=Counter(x["independent_structures"] for x in groups)
        gsummary=Counter()
        for v in pairs:
            n=v["abs_delta"]
            k="<.01" if n<.01 else "[.01,.05)" if n<.05 else "[.05,.10]" if n<=.10 else ">.10"
            gsummary[k]+=1
        combined=defaultdict(list)
        for p in pairs:combined[p["comp_key"]].append(p["abs_delta"])
        output[mode]=dict(compositions=len(groups),groups_ge2=len(repeating),groups_ge3=sum(r["independent_structures"]>=3 for r in groups),
          group_counts=hist,structures_in_repeats=sum(q["independent_structures"] for q in repeating),
          structures=sum(q["independent_structures"] for q in groups),repeated_fraction=bootstrap_groups([q["independent_structures"]>=2 for q in groups]),
          labels_repeat_traced=len(repeating),groups_verified_same_protocol=0,groups_same_source=sum(q["source_count"]==1 for q in repeating),
          pairs=len(pairs),pairs_same_source=sum(q["same_source"] for q in pairs),pairs_verified_same_protocol=0,pair_gap_bin_counts=gsummary,
          pairs_same_system=sum(q["same_frozen_system"] for q in pairs),
          energy={k:bootstrap_groups([q[k] for q in repeating]) for k in ("span","std","variance","median_abs_deviation")} if repeating else {},
          mean_abs_pair_gap_equal_formula_weight=bootstrap_groups([np.mean(v) for v in combined.values()]) if pairs else None)
    return output


def main():
    begin=monotonic()
    sources_n=verify()
    originals={r["Group_ID"]:r for r in csvrows(MAN)}
    lock_scopes={r["Group_ID"]:k for k in ("train","val") for r in csvrows(P27/f"data_manifest/A_{k}.csv")}
    assert Counter(lock_scopes.values())=={"train":1847,"val":238}
    audit_groups=[r for gid,r in originals.items() if gid in lock_scopes]
    receipts={int(a["raw_cif_index"]):a for a in csvrows(RECEIPT)}
    mini=csvrows(MINI)
    full_mp={part:csvrows(ORIGIN/f"{part}.csv") for part in ("train","val","test")}
    project=read(CIFSRC)
    p26_scopes=Counter(r["Split"] for r in originals.values())
    key_receipts=[source_receipt(r,receipts,mini,full_mp,project) for r in audit_groups]
    table(DATA/"property_provenance_manifest.csv",key_receipts)
    table(DATA/"protected_group_inventory.csv",[
        dict(group=g,split=r["Split"],structure_id=r["Structure_ID"],snapshot_version=r["Dataset_Version"],
             c_if_sha=r["CIF_SHA256"],status="P26_TEST_SEALED" if r["Split"]=="test" else "P26_TRAIN_EXCLUDED")
        for g,r in originals.items() if g not in lock_scopes])
    conflicts_prov=[p for p in key_receipts if p["classification"]!="SNAPSHOT_TRACEABLE"]
    assert len(key_receipts)==len({p["group"] for p in key_receipts})
    official_features={r["group"]:r for r in csvrows(HISTFEAT)}
    train_original=[r for r in originals.values() if r["Split"]=="train"]
    with np.load(P38GEO,allow_pickle=False) as archive:
        rdf=archive["rdf"]; angle=archive["angle"]; vol=archive["volume"]; index=archive["source_index"]
        cached={train_original[int(i)]["Group_ID"]:(a,float(b),c) for i,a,b,c in zip(index,rdf,vol,angle,strict=True)}
    assert len(cached)==len(train_original)
    work=[(r,official_features[r["Group_ID"]],cached.get(r["Group_ID"])) for r in audit_groups]
    with ProcessPoolExecutor(max_workers=16) as pool:
        rows=list(pool.map(fixture,work,chunksize=12))
    reps,excluded,comparison,conflicts=equivalence(rows,originals)
    excluded.update(z["group"] for z in conflicts_prov)
    goods=[]
    for row in rows:
        g=row["group"]
        row["crystal_identity"]=reps[g]
        row["retained"]=g==reps[g] and g not in excluded
        if row["retained"]:goods.append(row)
    table(DATA/"crystal_group_manifest.csv",rows)
    table(DATA/"structure_matcher_pairs.csv",comparison)
    table(DATA/"label_conflicts.csv",conflicts,["left","right","comp_key","cause","delta"])
    table(DATA/"source_label_conflicts.csv",conflicts_prov,list(key_receipts[0]))
    table(DATA/"eligible_features.csv",goods)
    all_groups=[]; all_pairs=[]
    for mode in ("train","validation","train_plus_validation"):
        eligible=[r for r in goods if mode=="train_plus_validation" or r["split"]==mode]
        orig=Counter(r["comp_key"] for r in rows if mode=="train_plus_validation" or r["split"]==mode)
        g,p=cohort_summary(eligible,mode,conflicts,orig)
        all_groups.extend(g); all_pairs.extend(p)
    table(DATA/"composition_group_manifest.csv",all_groups)
    table(DATA/"multi_structure_compositions.csv",[g for g in all_groups if g["independent_structures"]>=2])
    table(DATA/"within_composition_pairs.csv",all_pairs)
    audit=dict(source_check_files=sources_n,p26_scope=p26_scopes,counts=Counter(r["split"] for r in goods),
        geo_cache_counts=Counter(r["geometry_origin"] for r in rows),source_classes=Counter(r["classification"] for r in key_receipts),
        distinct_source_protocols_verified=0,task_ids_present=sum(bool(r["task_id"]) for r in key_receipts),
        matches=Counter(r["match"] for r in comparison),source_conflicts=len(conflicts_prov),conflicts=len(conflicts),
        duplicate_rows=sum(g!=r for g,r in reps.items()),excluded_by_conflict_or_indeterminate=sorted(excluded),
        reliable_space_group=sum(r["space_group_reliable"] for r in rows),descriptive=stats(all_groups,all_pairs),seconds=monotonic()-begin)
    dump(DATA/"audit.json",audit)
    print(json.dumps(audit,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
