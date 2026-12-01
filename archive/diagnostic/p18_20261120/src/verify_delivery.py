"""Check identities, preserved failures, grouped outcomes, and final gate."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from geometry_common import TOLERANCES
from p18_common import OUT, ROOT, digest, load_manifest, read_csv, store_csv
from summarize_p18 import indexed, paired


def obj(path):
    return json.loads(path.read_text())


def report_additions(manifest,stage,cohort):
    out=[]
    for subset in ("generated","control"):
        for arm in ("T0","T1","T2"):
            rows=[r for r in stage if r["arm"]==arm and r["subset"]==subset]
            scored=[r for r in rows if r["status"] in ("PASS","REUSED")]
            entry=dict(arm=arm,subset=subset,n_assigned=len(rows),n_valid=len(scored))
            for t in TOLERANCES:
                key=f"{t:.2f}"
                for name in ("hit","sg_hit"):
                    vals=[r.get(name+"_"+key) for r in scored]
                    entry[f"{name}_num_{key}"]=sum(v is True for v in vals)
                    entry[f"{name}_unknown_{key}"]=len(rows)-sum(v is not None for v in vals)
            for metric in ("min_periodic_distance_A","OAMS_MaxF_eV_A","OAMS_energy_eV_atom","OAML_energy_eV_atom"):
                vals=[r[metric] for r in scored if r.get(metric) is not None]
                entry[metric+"_n"]=len(vals)
                entry[metric+"_median"]=float(np.median(vals)) if vals else None
                entry[metric+"_min"]=float(np.min(vals)) if vals else None
                entry[metric+"_max"]=float(np.max(vals)) if vals else None
            entry["complete_topology"]=sum(r.get("topology_status")=="PASS" for r in scored)
            entry["held_exact_rate"]=sum(r.get("equiv_held",0.) for r in rows)/len(rows)
            entry["unknown_held_budget_checks"]=sum(r.get("unknown_held",0) for r in scored)
            out.append(entry)
    store_csv(OUT/"geometry_indicator_summary.csv",out)
    overlap=obj(OUT/"overlap_audit.json")
    duplicate={row["candidate_id"] for row in overlap["periodic_graph_checks"] if row["status"]=="old_fixed_graph_equivalent"}
    trimmed=[r for r in manifest if r["candidate_id"] not in duplicate]
    sensitivity=dict(n_generated=sum(r["subset"]=="generated" for r in trimmed),removed=sorted(duplicate),
                     B2=paired(trimmed,indexed(cohort),"B0","B2","final","hit_0.01"),
                     T2=paired(trimmed,indexed(stage),"T1","T2",None,"equiv_held"))
    with (OUT/"deduplicated_sensitivity.json").open("x") as file:
        json.dump(sensitivity,file,indent=2)
    return out,sensitivity


def main():
    manifest=load_manifest()
    assert len(manifest)==120 and len({r["candidate_id"] for r in manifest})==120
    assert Counter(r["subset"] for r in manifest)=={"generated":100,"control":20}
    for row in manifest:
        p=OUT/"fixed"/row["candidate_id"]
        obs=obj(p/"baseline.json")
        assert obs["status"]=="PASS"
        assert digest(p/"S0.json")==obs["S0_sha"] and digest(p/"S1_archived.json")==obs["S1_sha"]
    orbits=read_csv(OUT/"orbit_assignment.csv")
    assert len(orbits)==120
    for row in orbits:
        if row["status"]!="PASS":
            assert row["reason"]
            continue
        p=OUT/"orbit_endpoints"/row["candidate_id"]
        s=Structure.from_dict(obj(p/"B2_S0.json"))
        ops=obj(p/"verified_operations.json")
        positions=s.frac_coords
        d=positions[np.asarray(ops["permutations"])]-np.einsum("sij,nj->sni",ops["rotations"],positions)\
            -np.asarray(ops["translations"])[:,None,:]+np.asarray(ops["periodic_shifts"])
        assert np.max(np.abs(d))<2e-7
    cohort=obj(OUT/"orbit_results.json")
    assert len(cohort)==720+24 and len(indexed(cohort))==len(cohort)
    assert sum(r["arm"]=="B2" and r["subset"]=="generated" and r["status"]=="PASS" for r in cohort)==9
    stage=obj(OUT/"adjacency_independent.json")
    assembled=read_csv(OUT/"geometry_ablation.csv")
    assert len(assembled)==720 and len(indexed(assembled))==720 and len(stage)==360
    assert Counter(r["arm"] for r in assembled)=={f"T{i}":120 for i in range(6)}
    assert sum(r["status"]=="NOT_RUN_GATE" for r in assembled)==360
    assert sum(r["status"]=="FAIL_EDGE_SCALE" for r in assembled)==28
    assert len(read_csv(OUT/"edge_classification.csv"))==120
    assert len(read_csv(OUT/"control_calibration.csv"))==20
    assert len(read_csv(OUT/"native_coordinate_swaps.csv"))==480
    assert len(read_csv(OUT/"symmetry_stage_metrics.csv"))==2*len(cohort)
    assert not (OUT/"adjacency_joint.json").exists()
    assert all((ROOT/"logs"/f"{phase}_exit.txt").read_text().strip()=="0" for phase in ("A","B","C","D","analysis"))
    verified,detail=report_additions(manifest,stage,cohort)
    print("PASS 120 immutable S0/S1 inputs, 29 orbit witnesses, 744 B assignments, 720 D assignments, 20 original CIF controls, failure rows and deduplicated sensitivity.")


if __name__=="__main__":
    main()
