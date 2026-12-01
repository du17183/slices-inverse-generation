import collections
import csv
import math
from pathlib import Path

import numpy as np
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from structure_metrics import ROOT, basic_geometry, load, sha, short_distances, state_sha, write_json

P11=ROOT.parent/"20261121_compute-1_mattergpt_p11"
P10=ROOT.parent/"20261121_compute-1_mattergpt_p10"
P13=ROOT.parent/"20261121_compute-1_mattersim_p13"


def csv_out(path, rows):
    with (ROOT/path).open("x") as f:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def pairs(atoms):
    radii=covalent_radii[atoms.numbers]
    if not np.isfinite(radii).all() or min(radii)<=0:
        raise ValueError("unknown radius")
    radius=max(float(2.4*max(radii)),float(min(atoms.cell.lengths())+1e-6))
    i,j,d=neighbor_list("ijd",atoms,radius,self_interaction=False)
    return radii,i,j,d


def audit():
    master=P11/"audit/Candidate_Master_Table.csv"
    mapping=P10/"Request_Endpoint_Mapping.csv"
    h=P11/"audit/Historical_Calculation_Records.csv"
    p10={r["request_id"]:r for r in read(mapping)}
    historical={r["request_id"]:r for r in read(h) if r["kind"]=="historical_MLIP_decode"}
    excluded_digests={r["input_cif_sha256"] for r in load(P13/"audit/source_manifest.json")["inputs"].values()}
    types=set(load(P13/"audit/nequip_compiled_metadata.json")["nequip_s"]["type_names"].replace(","," ").split())
    full=[r for r in read(master) if r["archived_full_endpoint"]=="True"]
    assert len(full)==len({r["request_id"] for r in full})==3832
    excluded={r["Independent_Structure_ID"] for r in full if r["CIF_ID"] in excluded_digests}
    properties={}
    paths={}
    records=[]
    for item in full:
        request,cif,expected=item["request_id"],item["final_cif"],item["CIF_ID"]
        exact=expected==item["final_cif_sha256"]==p10[request]["final_cif_sha256"]
        if cif not in paths:
            p=Path(cif)
            paths[cif]=sha(p) if p.is_file() else None
        exact=exact and paths[cif]==expected
        if exact and expected not in properties:
            try:
                s=Structure.from_file(cif)
                if not s.is_ordered:
                    raise ValueError("partial occupancy")
                a=AseAtomsAdaptor.get_atoms(s)
                d=basic_geometry(a)
                rad,i,j,dist=pairs(a)
                if not len(dist):
                    raise ValueError("empty periodic neighbor enumeration")
                mask=dist<=1.2*(rad[i]+rad[j])
                d.update(nat=len(a),mean_coordination=float(np.bincount(i[mask],minlength=len(a)).mean()),
                         parse_ok=True,supported=int(max(a.numbers))<=94 and set(a.get_chemical_symbols())<=types,
                         state_sha256=state_sha(a),formula=s.composition.reduced_formula,
                         elements=";".join(sorted(set(a.get_chemical_symbols()))),
                         min_periodic_distance_A=float(dist.min()),
                         input_collision=bool((dist<.52*(rad[i]+rad[j])).any()),
                         input_cell_anomaly=d["cell_condition"]>30)
                properties[expected]=d
            except Exception as exc:
                properties[expected]={"parse_ok":False,"error":repr(exc)}
        d=properties.get(expected,{}) if exact else {"parse_ok":False,"error":"missing or mismatched CIF/P10 SHA"}
        group=item["Independent_Structure_ID"]
        r={k:item[k] for k in ("request_id","cohort","target_eform","target_gap","raw_graph_edges","f_block","high_Z",
                              "actual_crystal_system","actual_space_group","terminal_formation_energy_ml_eV_atom",
                              "terminal_bandgap_alignn_eV","decode_wall_seconds","convergence_recorded","decoder_backend",
                              "reconstruction_status","timing_spans_seconds","stage_paths_json")}
        r.update(d,cif=cif,cif_sha256=expected,structure_id=group,sha_verified=bool(exact),p13_holdout=group in excluded,
                 eligible=bool(exact and d.get("parse_ok") and d.get("supported") and group and group not in excluded),
                 historical_optimization_iterations=None,historical_optimizer_seconds=historical.get(request,{}).get("optimizer_run"))
        records.append(r)
    by_group=collections.defaultdict(list)
    for r in records:
        if r["eligible"]:
            by_group[r["structure_id"]].append(r)
    def labels(x):
        try:
            return all(math.isfinite(float(x[k])) for k in ("target_eform","target_gap","terminal_formation_energy_ml_eV_atom","terminal_bandgap_alignn_eV"))
        except (ValueError,TypeError):
            return False
    reps=[]
    for key,items in sorted(by_group.items()):
        r=min(items,key=lambda x:(not labels(x),x["request_id"],x["cif_sha256"])).copy()
        r.update(request_multiplicity=len(items),exact_hash_multiplicity=len({x["cif_sha256"] for x in items}),
                 both_proxies_and_targets=labels(r))
        reps.append(r)
    write_json(ROOT/"audit/eligible_representatives.json",reps)
    csv_out("audit/historical_endpoint_manifest.csv",records)
    counts=dict(full_requests=len(records),unique_cifs=len(properties),unique_strict=len({r["structure_id"] for r in records}),
                eligible_requests=sum(r["eligible"] for r in records),eligible_independent=len(reps),
                sha_verified=sum(r["sha_verified"] for r in records),held_clusters=sorted(excluded),
                unsupported=sum(r.get("parse_ok",False) and not r.get("supported",False) for r in records),
                failed_parse=sum(not r.get("parse_ok",False) for r in records),
                input_collisions=sum(r.get("input_collision",False) for r in records),
                input_degenerate=sum(r.get("input_cell_anomaly",False) for r in records),
                historical_iterations_coverage=0,historical_efs_pairs_in_eligible_frame=0)
    write_json(ROOT/"audit/dataset_counts.json",counts)
    print(counts,flush=True)

if __name__=="__main__":
    audit()
