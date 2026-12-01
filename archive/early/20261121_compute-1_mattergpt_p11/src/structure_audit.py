"""Group actual crystal structures and match against the frozen local public snapshots."""
import io
import json
import pickle
import time
import warnings
from collections import defaultdict,Counter
from functools import lru_cache
from itertools import combinations

import lmdb
import numpy as np
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Composition,Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from common import BASE, OUT, P10, digest, json_data, load_csv, write_csv, write_json

STRICT=dict(ltol=.10,stol=.15,angle_tol=3,primitive_cell=True,scale=False,attempt_supercell=False)
NEAR=dict(ltol=.20,stol=.30,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)
STRICT_MATCHER=StructureMatcher(**STRICT,comparator=ElementComparator())
NEAR_MATCHER=StructureMatcher(**NEAR,comparator=ElementComparator())


class PrimitiveUnpickler(pickle.Unpickler):
    """Read primitive Python data containers only, as used in the release LMDB."""
    def find_class(self,module,name):
        raise pickle.UnpicklingError(f"unexpected serialized global {module}.{name}")

def get_entry(txn,key):
    blob=txn.get(key.encode("ascii"))
    return (PrimitiveUnpickler(io.BytesIO(blob)).load(), digest(blob)) if blob is not None else (None,None)

def fit_both(m,s,t):
    return bool(m.fit(s,t) and m.fit(t,s))

def record_quality(s,t):
    constrained=STRICT_MATCHER.get_rms_dist(s,t)
    if constrained is not None:
        reverse=STRICT_MATCHER.get_rms_dist(t,s)
        if reverse is not None:
            return True,True,max(constrained[0],reverse[0]),max(constrained[1],reverse[1])
    near=NEAR_MATCHER.get_rms_dist(s,t)
    if near is not None:
        reverse=NEAR_MATCHER.get_rms_dist(t,s)
        if reverse is not None:
            return False,True,max(near[0],reverse[0]),max(near[1],reverse[1])
    return False,False,None,None

@lru_cache(maxsize=None)
def load_structure(path):
    return Structure.from_file(path)

def geometry(s):
    primitive=s.get_primitive_structure(tolerance=.1).get_reduced_structure("niggli")
    sites=sorted((str(site.specie),*np.round(site.frac_coords % 1,8).tolist()) for site in primitive)
    payload={"primitive_reduced_lattice":np.round(primitive.lattice.matrix,8).tolist(),"sites":sites}
    short=s.get_neighbor_list(.5)[3]
    try:
        sg=SpacegroupAnalyzer(s,symprec=.1,angle_tolerance=5)
        space_group=sg.get_space_group_number()
        crystal=sg.get_crystal_system()
    except (TypeError,ValueError,RuntimeError):
        space_group,crystal=None,None
    elements=sorted(s.composition.elements,key=lambda e:e.Z)
    return dict(nsites=len(s),n_primitive=len(primitive),volume_A3=s.volume,
                volume_A3_per_atom=s.volume/len(s),chemical_system=s.composition.chemical_system,
                reduced_formula=s.composition.reduced_formula,space_group_id=space_group,crystal_system=crystal,
                fingerprint_niggli_sha256=digest(json.dumps(payload,sort_keys=True).encode()),
                fingerprint_scope="diagnostic, not translation invariant",
                has_neighbor_lt_half_angstrom=bool(np.any(short<.5)),
                period4_d_electrons=any(21<=e.Z<=30 for e in elements),
                transition_metal=any(e.is_transition_metal for e in elements),
                f_block=any(e.is_lanthanoid or e.is_actinoid for e in elements),
                high_Z=any(e.Z>=72 for e in elements),max_Z=max(e.Z for e in elements),
                elements=";".join(e.symbol for e in elements))

def partition(shas,matches,tag):
    groups=[]
    for item in sorted(shas):
        for g in groups:
            if all(matches.get(frozenset((item,x)),{}).get(tag,False) for x in g):
                g.append(item)
                break
        else:
            groups.append([item])
    return groups

def native_reference():
    dataset=BASE/"upstream/MatterGPT"
    raw=json_data(dataset/"0_dataset/cifs_filtered.json")
    rows=load_csv(dataset/"raw_mp20_dataset_mini.csv")
    mini={}
    for x in rows:
        key=digest(x["cif"].encode())
        mini.setdefault(key,[]).append(x)
    manifest=json_data(BASE/"p15_20261120/configs/split_manifest_v2.json")
    strict_train={r["representative"] for r in manifest["groups"] if r["split"]=="train"}
    legacy_train={a[0] for r in manifest["groups"] for a in r["original_alias_rows"] if a[1]=="train"}
    out=defaultdict(list)
    join=0
    for i,r in enumerate(raw):
        sha=digest(r["cif"].encode())
        refs=[m for m in mini.get(sha,[]) if abs(float(m["band_gap"])-r["band_gap"])<1e-8
              and abs(float(m["formation_energy_per_atom"])-r["formation_energy_per_atom"])<1e-8]
        ids=sorted({a["material_id"] for a in refs})
        d=refs[0] if len(ids)==1 else {}
        join+=bool(d)
        s=Structure.from_str(r["cif"],fmt="cif")
        out[s.composition.reduced_formula].append(dict(idx=i,ref_sha256=sha,
            fixed_train=i in strict_train,legacy_train=i in legacy_train,mat_id=d.get("material_id"),
            database_formation_energy=r["formation_energy_per_atom"],database_bandgap=r["band_gap"],
            database_e_above_hull=d.get("e_above_hull"),structure=s))
    return out,dict(n=len(raw),native_mini_rows=len(rows),native_mini_identity_success=join,
                    fixed_train=len(strict_train),legacy_train=len(legacy_train))

def ref_rows(txn,formula,chem):
    key=f"{chem}.{formula}"
    count,_=get_entry(txn,key+".length")
    if count is None:
        return [],0
    result=[]
    for i in range(count):
        pk=f"{key}.{i}"
        row,digest_bytes=get_entry(txn,pk)
        if not isinstance(row,dict) or "structure" not in row:
            raise ValueError(f"missing LMDB structure {pk}")
        struct=Structure.from_dict(row["structure"])
        if struct.composition.reduced_formula!=formula:
            raise ValueError(f"LMDB composition mismatch {pk}")
        result.append((pk,digest_bytes,row,struct))
    return result,count

def main():
    t0=time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run(t0)

def run(t0):
    all_rows=load_csv(P10/"equivalence/request_endpoint_classes.csv")
    refs,ref_meta=native_reference()
    print("Official mini identities",ref_meta,flush=True)
    rows={}
    requests=defaultdict(list)
    for r in all_rows:
        if r["final_cif_sha256"]:
            rows.setdefault(r["final_cif_sha256"],r)
            requests[r["final_cif_sha256"]].append(r)
    assert len(rows)==2425
    enriched={}
    buckets=defaultdict(list)
    for h,r in rows.items():
        s=load_structure(r["final_cif"])
        geo=geometry(s)
        assert geo["reduced_formula"]==r["final_cif_formula"]
        buckets[geo["reduced_formula"]].append(h)
        enriched[h]={"CIF_ID":h,"path":r["final_cif"],"first_request":r["request_id"],
                      "requests":len(requests[h]),"request_ids":json.dumps([x["request_id"] for x in requests[h]]),
                      "cohorts":";".join(sorted({x["cohort"] for x in requests[h]})),**geo}
    pair_audit=[]
    n_clusters=Counter()
    for formula,shas in sorted(buckets.items()):
        inside={}
        for a,b in combinations(sorted(shas),2):
            x,y=load_structure(rows[a]["final_cif"]),load_structure(rows[b]["final_cif"])
            strict,near,rms,maximum=record_quality(x,y)
            row=dict(formula=formula,cif_a=a,cif_b=b,strict=bool(strict),near=bool(near),
                     rms_norm=rms,distance_max_norm=maximum,
                     same_E2=rows[a]["E2"]==rows[b]["E2"])
            pair_audit.append(row)
            inside[frozenset((a,b))]=row
        for tag in ("strict","near"):
            for cluster in partition(shas,inside,tag):
                n_clusters[tag]+=1
                key=f"{tag}_{n_clusters[tag]:05}"
                for h in cluster:
                    enriched[h][tag+"_structure_id"]=key
                    enriched[h][tag+"_class_size"]=len(cluster)
    write_csv(OUT/"structures/Structure_Deduplication.csv",enriched.values())
    write_csv(OUT/"structures/Global_Structure_Pairs.csv",pair_audit)
    print("Global classes",dict(n_clusters),"pairs",len(pair_audit),flush=True)
    matches=[]
    lmdb_details=[]
    novelty=[]
    denom=Counter()
    db=lmdb.open(str(OUT/"runtime/reference.lmdb"),subdir=False,readonly=True,lock=False,readahead=False)
    with db.begin() as txn:
        name,_=get_entry(txn,"name")
        chemical_systems,_=get_entry(txn,"chemical_systems")
        for nth,(formula,shas) in enumerate(sorted(buckets.items()),1):
            chem=enriched[shas[0]]["chemical_system"]
            ext,count=ref_rows(txn,formula,chem)
            denom["db_entries_considered"]+=count
            denom["native_reference_entries_considered"]+=len(refs[formula])
            if count:
                denom["formulas_indexed_in_db"]+=1
            for h in shas:
                s=load_structure(rows[h]["final_cif"])
                local=[]
                for ref in refs[formula]:
                    d=ref
                    strict,near,rms,maximum=record_quality(s,d["structure"])
                    if near or strict:
                        record=dict(CIF_ID=h,formula=formula,source="official_raw_mini",source_id=d["mat_id"] or str(d["idx"]),
                                    ref_cif_idx=d["idx"],source_structure_sha=d["ref_sha256"],strict=strict,near=near,rms_norm=rms,
                                    max_distance_norm=maximum,exact_cif_sha=h==d["ref_sha256"],fixed_train=d["fixed_train"],
                                    legacy_train=d["legacy_train"],formation_eV_atom=d["database_formation_energy"],
                                    band_gap_eV=d["database_bandgap"],source_hull_eV_atom=d["database_e_above_hull"],
                                    L3_eligible=False,L3_block="missing run convergence, exact snapshot and calculation linkage",
                                    reference_state="database relaxed, attach as provenance only")
                        matches.append(record)
                        local.append(record)
                public=[]
                for pk,record_sha,d,t in ext:
                    # Standard pymatgen pair comparison in both directions.
                    strict,near,rms,maximum=record_quality(s,t)
                    if not (strict or near):
                        continue
                    data,parameters=d.get("data",{}),d.get("parameters",{})
                    pseudo=parameters.get("potcar_spec",[])
                    record=dict(CIF_ID=h,formula=formula,source="MatterGen_MP2020_structure_snapshot",
                                source_id=str(data.get("material_id") or d.get("entry_id","")),strict=strict,near=near,
                                rms_norm=rms,max_distance_norm=maximum,source_entry_id=str(d.get("entry_id","")),
                                ref_cif_idx=None,source_structure_sha=digest(json.dumps(d["structure"],sort_keys=True).encode()),
                                source_task_id= data.get("task_id"), lmdb_key=pk,lmdb_value_sha256=record_sha,
                                entry_run_type=parameters.get("run_type") or data.get("run_type"),potcar_metadata=json.dumps(pseudo),
                                e_total_reference_eV=d.get("energy"),correction_eV=d.get("correction"),
                                ref_last_updated=json.dumps(data.get("last_updated")),volume_per_atom_ratio=(s.volume/len(s))/(t.volume/len(t)),
                                band_gap_eV=data.get("band_gap"),convergence_marker=data.get("converged"),
                                L3_eligible=False,L3_block="reference entry without a complete candidate-level calculation/electronic convergence record")
                    lmdb_details.append(record)
                    matches.append(record)
                    public.append(record)
                train=any(m["strict"] and (m["fixed_train"] or m["legacy_train"]) for m in local)
                public_known=any(m["strict"] for m in public) or any(m["strict"] and m["source_id"].startswith("mp-") for m in local)
                nearby=bool(local or public)
                category="A" if train else "B" if public_known else "C" if nearby else "E"
                in_cohort_train={r["cohort"] for r in requests[h] for m in local if m["strict"] and
                                 (m["legacy_train"] if r["cohort"]=="historical_legacy_1000" else m["fixed_train"])}
                novelty.append(dict(CIF_ID=h,strict_structure_id=enriched[h]["strict_structure_id"],
                       near_structure_id=enriched[h]["near_structure_id"],formula=formula,category=category,
                       fixed_train_strict=any(m["fixed_train"] and m["strict"] for m in local),
                       legacy_train_strict=any(m["legacy_train"] and m["strict"] for m in local),
                       same_model_train_cohorts=";".join(sorted(in_cohort_train)),
                       public_snapshot_strict=any(m["strict"] for m in public),
                       public_any_source_strict=public_known,native_mini_matching_rows=len(local),
                       public_matching_rows=len(public),public_formula_rows=count,
                       near_only_geometric_variant=category=="C",public_scope="MP2020 reference snapshot + official mini, no full public DB coverage",
                       independent_DFT_properties=False))
            if nth%400==0:
                print("matched formulas",nth,"of",len(buckets),flush=True)
    data={"public_snapshot_name":name,"database_entries_all_keys":db.stat()["entries"],
          "public_chemical_system_keys":len(chemical_systems),"candidate_unique_cif":len(rows),"n_candidate_formulas":len(buckets),
          "global_classes":dict(n_clusters),"public_matches_records":len(lmdb_details),
          "same_formula_pairs":len(pair_audit),"native_reference":ref_meta,
          "novelty_by_cif":dict(Counter(r["category"] for r in novelty)),
          "strict_matches_all_pairs":sum(r["strict"] for r in pair_audit),"near_matches_all_pairs":sum(r["near"] for r in pair_audit),
          "cross_e2_strict_matches":sum(r["strict"] and not r["same_E2"] for r in pair_audit),
          "cross_e2_near_matches":sum(r["near"] and not r["same_E2"] for r in pair_audit),
          "strict_contract":STRICT,"near_contract":NEAR,**denom,"seconds":time.perf_counter()-t0}
    write_csv(OUT/"structures/Novelty_Classification.csv",novelty)
    write_csv(OUT/"audit/Matched_Reference_Calculations.csv",matches)
    write_csv(OUT/"audit/Public_Snapshot_Matches.csv",lmdb_details)
    write_json(OUT/"structures/group_summary.json",data)
    db.close()
    print(data,flush=True)

if __name__=="__main__":
    main()
