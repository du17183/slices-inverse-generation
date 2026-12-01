from collections import Counter
from functools import reduce
from math import gcd
from common100 import *
import socket
import time
import numpy as np

start=time.monotonic()
assert socket.gethostname()=="compute-2"
assert all(sha(HOME/name)==h for h,name in (x.split() for x in (M/"protocol.sha256").read_text().splitlines()))
source={}
def t(p,expected=None):
    h=sha(p)
    assert expected is None or h==expected,(p,h,expected)
    source[str(p.relative_to(ROOT))]=h
    return p
trainpath=P[81]/"manifests/D20000_rows.json"
valpath=P[79]/"manifests/validation_rows.json"
testpath=P[82]/"manifests/heldout_condition_inputs.json"
test_receipt=read(t(P[82]/"manifests/heldout_condition_source.json"))
ref_src=Path(test_receipt["path"])
test_src=rows(t(ref_src,test_receipt["sha256"]))
holdsha=(t(P[82]/"manifests/heldout_condition_inputs.sha256")).read_text().split()[0]
test=read(t(testpath,holdsha))
train,dev=read(t(trainpath)),read(t(valpath))
assert [len(x) for x in (train,dev,test)]==[20000,238,238]
train_meta={r["structure_identity"]:r for r in rows(t(P[81]/"manifests/P81_supervised_data_manifest.csv"))}
doc=read(t(ROOT/"data/splits/split_manifest_v2.json"))
base_train=rows(t(ROOT/"data/splits/train.csv"))
base_valid=rows(t(ROOT/"data/splits/val.csv"))
base_test=rows(t(ROOT/"data/splits/test.csv"))
init=rows(t(P[81]/"manifests/initialization_exposure.csv"))
base_config=read(t(P[17]/"runs/eform/42/M1/config.json"))
assert len(init)==len(base_train)==1903
assert sum(int(r["p17_M1_update_draws"])>0 for r in init)==1903
test_meta={r["Group_ID"]:r for r in test_src}
vocab=read(t(P[93]/"runs/9301/manifests/input_identity.json"))["vocab"]
assert len(vocab)==183 and doc["vocab"] in (vocab,list(vocab),sorted(vocab,key=vocab.get)),type(doc["vocab"])
itos={i:k for k,i in vocab.items()}
def key(s):
    c=Counter(s)
    assert c
    n=reduce(gcd,c.values())
    return tuple(sorted((k,v//n) for k,v in c.items()))
def composition(r):
    return key(itos[r["ids"][i+1]] for i,j in enumerate(r["roles"]) if j==1)
def words(r):
    return " ".join(itos[k] for k in r["ids"][1:-1])
groups=doc["groups"]
if isinstance(groups,list):
    group_meta={r.get("group_id",r.get("group",r.get("id"))):r for r in groups}
else:
    group_meta=groups
assert len(test_meta)==238
assert all(r["source_cif_sha256"]==test_meta[r["group"]]["CIF_SHA256"] and
           words(r)==test_meta[r["group"]]["SLICES"] for r in test)
def scope_ids(a): return {r["group"] for r in a}
assert not (scope_ids(train)&scope_ids(test) or scope_ids(dev)&scope_ids(test) or scope_ids(train)&scope_ids(dev))
assert all(train_meta[r["group"]]["admitted_train"]=="True" for r in train)
tmat={train_meta[r["group"]]["material_id"] for r in train}|{r["source_material"] for r in init}
tsha={train_meta[r["group"]][k] for r in train for k in ("original_cif_sha256","serialized_structure_sha256")}
tmatdis={r["Material_ID"] for r in test_src}
tshadis={r["CIF_SHA256"] for r in test_src}
assert not (tshadis&tsha or tmatdis&tmat)
# P14/P17 used the original 1903 parent groups. All are represented in D20000 or A_train/old manifests.
# P81 includes the full original mini mapping even for those later disallowed for new training.
material_to_formula={}
for r in train_meta.values():
    if r["material_id"] in tmat:
        words_r=r["slices"].split()
        import re
        elements=[x for x in words_r if re.fullmatch("[A-Z][a-z]?",x) and x in vocab]
        if elements:
            material_to_formula[r["material_id"]]=key(elements)
# Parent CSV retains the exact source SLICES even for 56 original groups excluded from later fine-tuning.
import re
candidates=[k for k in base_train[0] if "slices" in k.lower()]
assert len(candidates)==1,(base_train[0].keys())
candidates_val=[k for k in base_valid[0] if "slices" in k.lower()]
def from_native(seq):
    return key(x for x in seq.split() if re.fullmatch("[A-Z][a-z]?",x) and x in vocab)
base_comps={from_native(r[candidates[0]]) for r in base_train}
dev_comps={composition(r) for r in dev}
assert dev_comps=={from_native(r[candidates_val[0]]) for r in base_valid}
known_train={composition(r) for r in train}|base_comps
tapes=[]
cases=[]
for seed in SEEDS:
    root=P[93]/f"runs/{seed}"
    identity=read(t(root/"manifests/input_identity.json"))
    assert identity["D20000_sha256"]==sha(trainpath) and identity["validation_sha256"]==sha(valpath) and identity["vocab"]==vocab
    tape=t(root/f"manifests/D20000_seed{seed}_tape.npy",identity["tape_sha256"])
    draws=np.load(tape,allow_pickle=False)
    if draws.ndim==1:
        draws=draws.reshape(-1,32)
    assert draws.shape==(2000,32) and draws.min()>=0 and draws.max()<len(train)
    tapes.append(dict(seed=seed,draws=draws.size,unique_rows=len(set(draws.ravel().tolist()))))
    book=read(t(root/"manifests/test_owners.json"))
    specs=read(t(root/"test/configs/cases.json"))
    choices=read(t(root/"manifests/selection.json"))["choices"]
    cfg=read(t(root/"configs/protocol.json"))
    assert (cfg["temperature"],cfg["top_k"],cfg["top_p"],cfg["window"])==(.9,50,.9,415)
    for arm in ARMS:
        spec=specs[book[arm]]
        assert spec["sha256"]==choices[arm]["sha256"] and spec["step"]==2000
        t(Path(spec["path"]),spec["sha256"])
        cases.append(dict(seed=seed,arm=arm,**{k:spec[k] for k in ("path","step","sha256","method")}))
train=sorted(train,key=lambda r:uid("P100-train-v1|"+r["group"]))[:384]
rejected=[]
dev_keep=[]
for r in dev:
    if composition(r) in known_train:
        rejected.append(dict(split="dev",group=r["group"],reason="TRAIN_COMPOSITION_COLLISION"))
    else: dev_keep.append(r)
test_keep=[]
for r in test:
    if composition(r) in known_train|dev_comps:
        rejected.append(dict(split="test",group=r["group"],reason="TRAIN_OR_DEV_COMPOSITION_COLLISION"))
    else: test_keep.append(r)
assert len(test_keep)>=96 and len(dev_keep)>=96
meta=[]
for split,rr in (("train",train),("dev",dev_keep),("test",test_keep)):
    for row in rr:
        meta.append(dict(split=split,group=row["group"],sequence_sha256=uid(words(row)),n_endpoints=sum(x in (2,3) for x in row["roles"])))
    dump(M/f"{split}_rows.json",rr)
dump(M/"cases.json",cases)
dump(M/"vocabulary.json",vocab)
csvout(M/"request_manifest.csv",meta)
csvout(M/"excluded_groups.csv",rejected)
csvout(M/"input_hashes.csv",[dict(path=k,sha256=h) for k,h in sorted(source.items())])
dump(M/"split_receipt.json",dict(status="PASS",source_counts=dict(train_source=20000,dev_source=238,test_source=238),
     counts=dict(train=len(train),dev=len(dev_keep),test=len(test_keep)),tapes=tapes,
     P14_P17_train_groups=len(base_train),cross_sets_group_material_cif_collision=0,
     cross_equivalent_view_action="exclude any identical reduced elemental composition across scopes (sufficient guard; excludes some distinct structures)",
     historical_test_usage="P82 and P97 condition response used A_test as evaluation. Excluded from P93 train/dev selection, not newly unseen to project.",
     selection_path="P93 generation dev and P79 validation, no A_test",
     tokenizer_sha256=sha(M/"vocabulary.json"),cpu_wall_s=time.monotonic()-start))
print(read(M/"split_receipt.json"),flush=True)
