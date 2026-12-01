"""Authenticate the original P14 -> P17 -> P93 checkpoint ancestry."""
import subprocess
from common100 import *

path=P[17]/"runs/eform/42/M1/config.json"
reference=read(path)
i=read(P[93]/"runs/9301/manifests/input_identity.json")
initial=Path(i["start_checkpoint"])
base=EXP/"baseline_eform_seed42/baseline.pt"
split=ROOT/"data/splits/split_manifest_v2.json"
for file,expected in ((initial,i["start_sha256"]),(base,reference["base_weight_sha"]),(split,reference["base_split_sha"])):
    assert sha(file)==expected,file
x=rows(P[27]/"data_manifest/A_test.csv")
y=rows(ROOT/"data/splits/test.csv")
tokens=lambda rr:{tuple(j["SLICES"].split()) for j in rr}
assert tokens(x)==tokens(y) and len(tokens(x))==len(x)==len(y)==238
commit=subprocess.check_output(["git","-C",str(ROOT/"repositories/SLICES-v4.0.2"),"rev-parse","HEAD"],text=True).strip()
dump(M/"ancestry_verification.json",dict(P17_start=str(initial),P17_sha256=i["start_sha256"],
     P14_ancestor=str(base),P14_sha256=reference["base_weight_sha"],
     source_split=str(split),source_split_sha256=reference["base_split_sha"],
     A_test_original_token_sequence_set_count=len(x),normalization="whitespace tokenization only",SLICES_commit=commit))
