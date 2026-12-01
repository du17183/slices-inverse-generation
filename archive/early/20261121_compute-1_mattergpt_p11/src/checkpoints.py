"""Verify the four historical fixed-fold checkpoint identities and gather run contracts."""
from pathlib import Path

from common import BASE,OUT,P9,load_csv,json_data,sha,write_csv,write_json

mods=json_data(P9/"audit/local_checkpoints.json")
fixed=[r for r in mods if r["id"].startswith(("P15","P16"))]
assert len(fixed)==4
ref=BASE/"p15_20261120/configs"
manifest=json_data(ref/"split_manifest_v2.json")
targets=["formation_energy_per_atom","band_gap"]
rows=[]
for m in fixed:
    for key in ("checkpoint","config_file","vocab_file"):
        expected=m[{"checkpoint":"sha256","config_file":"config_sha256","vocab_file":"vocab_sha256"}[key]]
        assert sha(m[key])==expected,m[key]
    vm=json_data(m["vocab_file"])
    vocab=vm.get("stoi",vm)
    values=sorted(vocab,key=vocab.get) if isinstance(vocab,dict) else vocab
    assert values==manifest["vocab"] and len(values)==183
    metadata=Path(m["checkpoint"]).parent
    config=json_data(metadata/"execution.json")
    log=json_data(metadata/"summary.json")
    assert m["config"]["block_size"]==415 and m["config"]["num_props"]==2
    rows.append({"model":m["id"],"checkpoint":m["checkpoint"],"sha256":m["sha256"],
                 "config_SHA256":m["config_sha256"],"vocab_SHA256":m["vocab_sha256"],
                 "vocab_size":183,"block_size":415,"numeric_targets":";".join(targets),
                 "symmetry_dim":m["config"]["sym_dim"],"params":m["n_parameters"],
                 "epochs":log.get("epochs"),"batch":config.get("batch"),"training_seed":config.get("seed"),
                 "learning_rate":config.get("lr"),"execution_path":str(metadata/"execution.json"),
                 "best_validation_ce":log.get("best_val_CE"),"historical_test_ce":log.get("test_CE"),
                 "SHA256_verified":True,"P9_cpu_strict_load":m["strict_cpu_tensor_load"],
                 "P11_new_forward":False})
write_csv(OUT/"mattergpt/Checkpoints.csv",rows)
write_json(OUT/"mattergpt/dataset_identity.json",{
    "manifest_sha256":sha(ref/"split_manifest_v2.json"),
    "train_sha256":sha(ref/"train.csv"),"validation_sha256":sha(ref/"val.csv"),"test_sha256":sha(ref/"test.csv"),
    "folds":{p:len(load_csv(ref/f"{p}.csv")) for p in ["train","val","test"]},
    "condition_order":targets})
print("Four weight, config and vocabulary files rehashed; no model instantiation",flush=True)
