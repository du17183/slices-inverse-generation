"""Audit exact P93 training overlap and the scope of prior exposure metadata."""
from core113 import *


def main():
    lock=read(M/"experiment_lock.json")
    p=E/"P81_supervised_data_scaling/manifests/D20000_rows.json"
    check(p,lock["training"][str(SEEDS[0])]["identity"]["D20000_sha256"])
    train=read(p)
    assert len(train)==20000 and len({r["group"] for r in train})==len(train)
    train_ids={r["group"] for r in train}
    manifest=P93/"runs/9301/manifests/P81_supervised_data_manifest.csv"
    historical_hash=next(row.split("  ",1)[0] for row in (P93/"SHA256SUMS").read_text().splitlines()
                         if row.endswith("  runs/9301/manifests/P81_supervised_data_manifest.csv"))
    check(manifest,historical_hash)
    origins_train={r["structure_identity"]:r for r in rows(manifest)
                   if r["admitted_train"]=="True" and r["structure_identity"] in train_ids}
    assert set(origins_train)==train_ids
    train_hashes={r["original_cif_sha256"] for r in origins_train.values()}
    train_materials={r["material_id"] for r in origins_train.values()}
    origins=E/"P104_equivalence_aware_transformer_pilot/manifests/P104_structure_identity_manifest.csv"
    check(origins,read(P111/"manifests/identity.json")["source"]["p104"])
    identity={r["structure_id"]:r for r in rows(origins)}
    found=[]
    for stage in ("pilot","test"):
        for r in read(M/f"{stage}_targets.json"):
            o=identity[r["target_id"]]
            assert o["original_cif_sha256"]==r["cif_sha256"] and o["material_id"]==r["material_id"]
            found.append(dict(stage=stage,target=r["target_id"],material=r["material_id"],cif_sha256=r["cif_sha256"],
                direct_group_overlap=r["target_id"] in train_ids, direct_CIF_overlap=r["cif_sha256"] in train_hashes,
                material_id_overlap=r["material_id"] in train_materials,
                local_P17_supervised_exposure=o["local_P17_supervised_exposure"]))
    assert not any(x["direct_group_overlap"] or x["direct_CIF_overlap"] for x in found)
    emit(M/"conditioning_exposure.csv",found)
    print(Counter((r["stage"],r["local_P17_supervised_exposure"]) for r in found),flush=True)


if __name__=="__main__":
    main()
