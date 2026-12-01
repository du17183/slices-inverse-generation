"""Trace historical P17 initialization data separately from newly admitted P81 data."""
from collections import Counter
from common81 import OUT,P26,ROOT,fields,read,save_csv,sha,dump
import data81

old=OUT.parent/"P17_cross_attention/runs/eform/42/M1"
initial=read(old/"config.json")
contract=ROOT/"data/splits/split_manifest_v2.json"
assert initial["base_split_sha"]==sha(contract)
tape=read(old/"train_permutations.json")
seen=Counter(i for b in tape for i in b)
ref={int(q["Frozen_Row"]):q for q in fields(P26/"reports/P26_dataset_A_manifest.csv") if q["Split"]=="train"}
assert len(ref)==len(seen)==1903 and ref.keys()==seen.keys()
data81.protection()
scan=[]
pair_count=0
for r in fields(P26/"data/p26_legacy_training_screen.csv"):
    oldrow=ref[int(r["Frozen_Row"])]
    assert oldrow["Group_ID"]==r["Group_ID"]
    d=oldrow["Structure_ID"]
    data81.CIF[d]=oldrow["CIF"]
    _,k,results=data81.held(dict(structure_id=d,composition=oldrow["Composition"]))
    pair_count+=k
    scan.append(dict(group=r["Group_ID"],source_material=r["Source_Material_ID"],p17_M1_update_draws=seen[int(r["Frozen_Row"])],
                P81_anchor_admission=r["Status"],reason=r["Reason"],
                P76R_formula_candidate_pairs=k,P76R_match_or_ambiguous=repr(results) if results else ""))
save_csv(OUT/"manifests/initialization_exposure.csv",scan)
stats=dict(P17_exposed_groups=len(seen),historical_val_test_equivalent=52,historical_label_ambiguity=4,
           P76R_pair_candidates=pair_count,P76R_pairs_matched_or_unresolved=sum(bool(r["P76R_match_or_ambiguous"]) for r in scan),
           P17_training_schedule_sha=sha(old/"train_permutations.json"))
dump(OUT/"manifests/initialization_exposure.json",stats)
print(stats,flush=True)
