"""Verified weaker ambiguity pairs and actual-cell mapping controls."""
from collections import Counter,defaultdict
import csv
import json

from pymatgen.core import Structure
from slices.core import SLICES

from orbit_dataset import align_cells,ds_record
from orbit_identifiability import records,orbit_key
from p19_common import CIFS, OUT, graph_of, jdump, save, store
from periodic_relation import relation


def main():
    data=[r for r in records() if r["status"]=="PASS" and r["complete_view"]]
    source=json.loads(CIFS.read_text())
    pick={r["structure_id"]:r for r in data}
    with (OUT/"orbit_ambiguity.csv").open() as f:
        classes=list(csv.DictReader(f))
    lower=[]
    for row in classes:
        if row["analysis_split"]!="all" or row["input_condition"]!="A2" or int(row["physical_multiplicity_count"])<2:
            continue
        ids=json.loads(row["member_ids"])
        a,b=map(pick.__getitem__,ids[:2])
        bare,proof=relation(graph_of(a,False),graph_of(b,False),seconds=3.)
        stronger,strong_proof=relation(graph_of(a,True),graph_of(b,True),seconds=3.)
        assert bare=="EQUIVALENT"
        note=dict(ids=ids,composition=a["composition"],system=a["crystal_system"],groups=[a["sg"],b["sg"]],
                  orbit_sizes=[a["orbit_sizes"],b["orbit_sizes"]],colored=stronger,witness=proof,
                  colored_witness=strong_proof)
        sub=OUT/"orbit_counterexamples"/"A2_weaker_pair"
        sub.mkdir()
        save(sub/"certificate.json",note)
        for tag,r in (("one",a),("two",b)):
            (sub/(tag+".cif")).write_text(source[r["cif_index"]]["cif"])
        lower.append(note)
    comp=defaultdict(list)
    for r in data:
        comp[(jdump(r["composition"]),r["sg"])].append(r)
    repeated=[r for r in comp.values() if len(r)>=2]
    differed=[r for r in repeated if len({orbit_key(x) for x in r})>1]
    labels_differed=[r for r in repeated if len({jdump(x.get("label_profile")) for x in r})>1]
    comp_rows=[dict(space_group=r[0]["sg"],group_size=len(r),members=jdump([x["structure_id"] for x in r]),
                    composition=jdump(r[0]["composition"]),n_orbit_multiplicities=len({orbit_key(x) for x in r}),
                    n_label_profiles=len({jdump(x.get("label_profile")) for x in r})) for r in repeated]
    store(OUT/"composition_space_group_polymorphs.csv",comp_rows)
    changed=[r for r in data if r["n_encoded"]!=r["n_standard"]]
    prefer=next(r for r in changed if r["sg"]==225 and r["n_encoded"]<=4)
    enc=Structure.from_dict(prefer["encoding_cell"])
    standard=Structure.from_dict(prefer["standard_cell"])
    tool=SLICES(graph_method="econnn",relax_model="none")
    native,native_graph=tool._run_with_primitive_fallback(standard,lambda s:(s,tool._crystal_graph_rep(s)))
    da,sa,ra=ds_record(standard)
    db,sb,rb=ds_record(native)
    link=align_cells(standard,native,da,db,sa,sb)
    ordinary=ds_record(enc)[2]
    save(OUT/"cell_setting_roundtrip_control.json",dict(id=prefer["structure_id"],raw_n=len(standard),native_n=len(native),
         conventional=standard.as_dict(),returned=native.as_dict(),original=enc.as_dict(),mapping=link,
         encoder_site_metadata=rb["original_to_standard"],orig_site_map=ordinary["original_to_standard"]))
    verified_a=sum(all(x["affine_verified_images"] for x in r["raw_symmetry"]["original_to_standard"]) for r in data)
    verified_b=sum(all(x["affine_verified_images"] for x in r["encoding_symmetry"]["original_to_standard"]) for r in data)
    save(OUT/"orbit_auxiliary_summary.json",dict(A2_pairs=lower,repeated_composition_sg_clusters=len(repeated),
         multiplicity_differing_same_comp_sg=len(differed),label_differing_same_comp_sg=len(labels_differed),
         standard_site_count_changed=len(changed),verified_raw_to_standard=verified_a,verified_encoded_to_standard=verified_b,
         conventional_roundtrip=dict(id=prefer["structure_id"],n=[len(standard),len(native)],status=link["status"])))
    print("extra orbit evidence",lower[:1],len(repeated),len(differed),len(changed),flush=True)


if __name__=="__main__":
    main()
