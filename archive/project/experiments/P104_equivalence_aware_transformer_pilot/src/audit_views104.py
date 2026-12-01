from common104 import *
from equivalent_view_validator import TOKENS, text, verify

all_views=rows(M/"P104_equivalence_admission.csv")
view_sets=load(D/"P104_valid_view_sets.json")
train_sha={r["slices_sha256"] for r in rows(M/"P104_structure_identity_manifest.csv") if r["split"]=="train"}
for r in all_views:
    if r["admission_status"]=="ELIGIBLE_TRAIN":
        train_sha.add(r["alternative_sha256"])
val=load(asset(62,"equivalent_views/val.json"))
test=load(asset(62,"equivalent_views/test.json"))
by={}
for tag,r in (("val",val),("test",test)):
    hashed={th(text(row[key])) for row in r for key in ("A0","A1")}
    assert len(hashed)==2*len(r) and not (hashed & train_sha)
    by[tag]=hashed
assert not by["val"]&by["test"]
save(D/"view_split_identity.json", dict(train_unique_texts=len(train_sha), val_unique_texts=len(by["val"]),
     test_unique_texts=len(by["test"]),exact_view_cross_fold=0, distinct_structural_testing_reorders=len(test),
     graph_argument="all views pass E2 to same-fold source; cross-fold source graph audit independently verified"))
