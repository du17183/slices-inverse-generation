import csv
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parents[1]
ROOT=H.parents[1]
E=ROOT/"experiments"
DXL=ROOT.parent


def sha(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda:f.read(1024*1024),b""):
            d.update(x)
    return d.hexdigest()


files=[]
for t in ("eform","bandgap","joint"):
    for s in (42,43,44):
        files.append((E/f"baseline_{t}_seed{s}/baseline.pt","P14 original project weights",None))
for s in (42,43,44):
    box=E/f"P46_mtp_k2_replication/runs/seed_{s}/M3/step_2000"
    files.append((box/"model.pt","P46 M3 standard K2",json.loads((box/"identities.json").read_text())["model_sha"]))
box=E/"P48_mtp_auxiliary_task_optimization/runs/W3/step_2000"
files.append((box/"model.pt","P48 W3",json.loads((box/"identities.json").read_text())["model_sha"]))
for path in (
    "data/splits/split_manifest_v2.json","configs/development.json","scripts/evaluate.py","scripts/property_proxy.py",
    "repositories/SLICES-v4.0.2/src/slices/core.py","repositories/SLICES-v4.0.2/src/slices/relax_backends.py",
    "repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json",
    "experiments/P30_constrained_curriculum/src/mask30.py","experiments/P30_constrained_curriculum/src/pipeline30.py",
    "experiments/P45_advanced_sequence_architecture/src/eval45.py","experiments/P28_fudge_mbr/src/reaudit28.py",
    "experiments/P28_fudge_mbr/data/proxy_P0_receipt.json","experiments/P28_fudge_mbr/data/proxy_audit.json",
    "experiments/P46_mtp_k2_replication/data/structure_backend.sha256",
    "experiments/P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv",
    "experiments/P26_dataset_reconstruction/data/p26_legacy_training_screen.csv",
    "experiments/P26_dataset_reconstruction/data/admission_contract.json",
    "experiments/P26_dataset_reconstruction/reports/P26_dataset_reconstruction.md",
    "experiments/P56_innovation_discovery/historical_audit/stages.tsv",
    "experiments/P57_grammar_addressed_ssm_memory/P57B/reports/P57B_decision.md",
    "experiments/P58_adaptive_compute_allocation/reports/P58_decision.md",
):
    files.append((ROOT/path,"frozen source/contract",None))
for s,k in (("S","19ace91e7fc1a2eaf457628db25b32935948b5fe29ea28f516e81bf531660c0b"),
            ("L","d5471e528161b67b74391917e190aefcac87b4dc8650eb7b2af4ec56aa6bd04e")):
    files.append((ROOT/f"runtime/cache/slices_nequip/NequIP-OAM-{s}-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth","frozen SLI2Cry CPU weights",k))
for prefix in (16,27,28,29,30,40,41,42,43,44,46,48,50,51,52,53,54,56):
    matches=sorted(E.glob(f"P{prefix}_*/reports/P{prefix}_decision.md"))
    files.extend((p,"historical decision or boundaries",None) for p in matches)
for i in (6,7,8):
    files.append((DXL/f"experiments/20261121_compute-1_sli2cry_p{i}/reports/P{i}_GO_STOP_Decision.md","traditional SLI2Cry optimization history",None))
files.append((DXL/"experiments/20261121_compute-1_mattergpt_p10/src/voltage_graph.py","P10 exact periodic graph helper",None))

with (H/"data_audit/historical_inputs.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(("path","role","bytes","sha256","historic_match"))
    for p,role,frozen in files:
        value=sha(p)
        stage=next((d for d in p.parents if (d/"SHA256SUMS").exists()),None)
        if stage is not None and frozen is None and stage!=ROOT:
            rel=str(p.relative_to(stage))
            for line in (stage/"SHA256SUMS").read_text().splitlines():
                fields=line.split(maxsplit=1)
                if len(fields)==2 and fields[1].removeprefix("./")==rel:
                    frozen=fields[0]
                    break
        if frozen is not None:
            assert value==frozen,(p,value,frozen)
        w.writerow((str(p.relative_to(DXL)),role,p.stat().st_size,value,"matched" if frozen else "current-only"))
print(len(files),"frozen inputs",flush=True)
