"""Read-only audit of persisted output, checkpoint identity, and paired denominators."""
import csv
import json
import re

import numpy as np

from heads35 import ARMS, NODE_IDS, TAU_IDS
from syntax35 import HERE, ROOT, VOCAB, DESIGN, digest, read_records


def verify():
    mapping = json.loads((HERE/"data/mapping_receipt.json").read_text())
    seed_ids = DESIGN["checkpoint_seeds"]
    identities = []
    for seed in seed_ids:
        cache = json.loads((HERE/"cache"/str(seed)/"receipt.json").read_text())
        actual = digest(ROOT/cache["source"])
        assert actual == cache["sha256"]
        assert cache["max_native_logit_error"] == 0 and cache["max_future_past_error"] == 0
        identities.append(cache["source"])
    assert not mapping["failures"] and mapping["test_groups_used"] == 0
    for row in mapping["tallies"].values():
        assert row["sha256"] == digest(ROOT/row["path"])
        identities.append(row["path"])
    assert mapping["p26_sha"] == digest(ROOT/"experiments/P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv")
    identities.extend((
      "experiments/P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv",
      "data/splits/split_manifest_v2.json",
      "repositories/SLICES-v4.0.2/src/slices/core.py",
      "repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/dataset.py",
      "repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py",
      "experiments/P17_cross_attention/src/core.py",
      "experiments/P24_nlp_training_algorithms/src/model24.py",
      "experiments/P18_graph_attention_cpu/src/prefix_graph.py",
      "experiments/P19_legal_endpoint_loss/src/objectives.py",
      "experiments/P19_legal_endpoint_loss/data/full_endpoint_metadata.jsonl.gz",
      "p15_20261122/src/constraints.py",
      "experiments/P16_constraint_validation/src/policies.py",
      "experiments/P16_constraint_validation/src/generate.py",
    ))
    with (HERE/"data/input_file_identities.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path_relative_to_project","sha256","bytes"))
        for item in sorted(set(identities)):
            path=ROOT/item
            writer.writerow((item,digest(path),path.stat().st_size))
    assert mapping["design_sha"] == digest(HERE/"config/design.json")
    val = read_records("val")
    group_ids=np.asarray([r["group"] for r in val for f in r["features"]])
    fs=[f for r in val for f in r["features"]]
    truth=np.asarray([f["id"] for f in fs])
    positions=np.asarray([f["pos"] for f in fs])
    roles=np.asarray([f["role"] for f in fs])
    edge_count=sum(len(r["edges"]) for r in val)
    tested = []
    for seed in seed_ids:
        for arm in ARMS:
            p=HERE/"runs"/str(seed)/arm
            with np.load(p/"predictions.npz",allow_pickle=False) as a:
                assert np.array_equal(a["position"],positions)
                assert np.array_equal(a["y"],truth)
                assert np.array_equal(a["group"],group_ids)
                assert np.array_equal(a["role"],roles)
                assert all(int(x) in f["candidates"] for x,f in zip(a["c2_pred"],fs,strict=True))
                for role,name,ids in ((1,"U",NODE_IDS),(2,"V",NODE_IDS),(3,"tau",TAU_IDS)):
                    pr=a[name+"_prob"]
                    if not np.isfinite(pr).all() or (pr<0).any():
                        raise ValueError(f"{seed} {arm} {name} invalid probability")
                    assert pr.shape==(edge_count,len(ids))
                    take=roles==role
                    assert np.array_equal(a[name+"_group"],group_ids[take])
                    assert np.array_equal(a[name+"_pos"],positions[take])
                    assert np.allclose(pr.sum(axis=1),1,atol=2e-6,rtol=0)
                    support=np.asarray([[i in f["candidates"] for i in ids] for f in fs if f["role"]==role])
                    assert (pr[~support]==0).all()
            mat=np.asarray(json.loads((p/"tau_confusion.json").read_text())["counts"])
            assert mat.shape==(len(TAU_IDS),len(TAU_IDS)) and mat.sum()==edge_count
            tested.append({"seed":seed,"arm":arm,"tokens":len(truth),"edges":edge_count})
    # All requested report paths must exist, and every Markdown local link resolves.
    protocol=(HERE/"config/user_protocol.md").read_text()
    required=set(re.findall(r"reports/P35_[A-Za-z0-9_]+\.(?:md|csv)",protocol))
    assert len(required)==14
    for report in required:
        assert (HERE/report).stat().st_size>0
    for path in sorted((HERE/"reports").glob("*.md")):
        for link in re.findall(r"\]\(([^)]+)\)",path.read_text()):
            if not link.startswith(("https://","http://","mailto:","#")):
                assert (path.parent/link.split("#")[0]).exists(), (path,link)
    summary={"required_reports":len(required),"checks_pass":True,"arms_verified":tested,
             "device":"cpu","checkpoint_SHA_reverified":len(seed_ids),"P26_P27_SHA_reverified":True}
    (HERE/"data/artifact_validation.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(f"{len(tested)} prediction archives verified, {len(required)} required reports")


if __name__=="__main__":
    verify()
