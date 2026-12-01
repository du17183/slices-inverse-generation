from common105 import *
import shutil
extra=[]
for n,names in {
  62:("src/loss62.py",), 63:("src/loss63.py","reports/P63_final_decision.md"),
  96:("src/status_contract.py","src/reconstruction_backend.py","reports/P96_final_decision.md"),
  103:("src/equivalence_validator.py","reports/P103_equivalence_definition.md","reports/P103_literature_catalog.csv"),
  104:("src/reva_training.py","reports/P104_final_decision.md","data/P104_summary.json",
       "manifests/training_contract.json","manifests/P104_selected_model_lock.sha256")
}.items():
    for rel in names:
        p=asset(n,rel)
        extra.append(dict(stage=n,relative_path=rel,sha256=registry(n)[rel]))
emit(M/"P105_methods_source_receipts.csv",extra)
p=asset(104,"manifests/training_contract.json")
c=M/"P104_training_contract_frozen_copy.json"
shutil.copyfile(p,c)
assert sha(c)==sha(p)
s=[x for x in data_rows(asset(104,"manifests/P104_equivalence_admission.csv"))
   if x["split"]=="test" and x["admission_status"]=="ELIGIBLE_HELDOUT_ONLY"]
keys=("structure_id","material_id","original_slices","alternative_slices","original_sha256","alternative_sha256",
      "certificate","node_mapping","edge_mapping","level2_result","level3_result","token_length","token_frequency_hash","c2")
assert len(s)==238
emit(M/"P105_test_equivalence_certificates.csv",({k:x[k] for k in keys} for x in s))
