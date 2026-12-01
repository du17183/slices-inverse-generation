"""Recover MP material IDs across the distributed mini table and serialized CIFs."""
import warnings
from collections import defaultdict, Counter

from pymatgen.core import Structure

from common import BASE,OUT,digest,json_data,load_csv,write_csv,write_json
from structure_audit import STRICT_MATCHER, fit_both


def key(r):
    return (round(float(r["formation_energy_per_atom"]),8),round(float(r["band_gap"]),8))


def main():
    source=BASE/"upstream/MatterGPT"
    mini=load_csv(source/"raw_mp20_dataset_mini.csv")
    raw=json_data(source/"0_dataset/cifs_filtered.json")
    labels=defaultdict(list)
    for r in mini:
        labels[key(r)].append(r)
    output=[]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i,r in enumerate(raw):
            candidates=labels[key(r)]
            a=Structure.from_str(r["cif"],fmt="cif")
            valid=[]
            for m in candidates:
                b=Structure.from_str(m["cif"],fmt="cif")
                if a.composition.reduced_composition==b.composition.reduced_composition and fit_both(STRICT_MATCHER,a,b):
                    valid.append(m)
            ids=sorted({m["material_id"] for m in valid})
            selected=valid[0] if len(ids)==1 else {}
            output.append(dict(ref_cif_idx=i,material_id=ids[0] if len(ids)==1 else None,
                               n_label_candidates=len(candidates),n_structural_matches=len(valid),
                               n_distinct_mat_ids=len(ids),n_cif_byte_matches=sum(r["cif"]==m["cif"] for m in valid),
                               input_cif_sha256=digest(r["cif"].encode()),
                               rows_with_hull_value=selected.get("e_above_hull"),source="release raw mini",
                               match_scope="two labels and unscaled symmetric crystal matching",
                               l3_candidate_validation=False))
    write_csv(OUT/"audit/Native_Mini_Lineage.csv",output)
    meta={"rows":len(output),"source_rows":len(mini),"matched_unique_ids":sum(r["material_id"] is not None for r in output),
          "unknown_or_ambiguous":sum(r["material_id"] is None for r in output),
          "provenance_state_counts":dict(Counter(str(r["n_distinct_mat_ids"]) for r in output))}
    write_json(OUT/"audit/native_mini_lineage_summary.json",meta)
    print(meta,flush=True)

if __name__=="__main__":
    main()
