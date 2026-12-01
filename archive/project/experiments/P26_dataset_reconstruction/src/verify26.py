"""Read-only verification of source, cross-clean training and held-out invariants."""
from collections import Counter
import csv
import re

from io26 import HERE,ROOT,digest,load,rows,text_sha


def main():
    report_names=(
      "data_provenance.md","data_provenance.csv","dataset_reconstruction.md","bandgap_conflict_analysis.md",
      "test_leakage_audit.md","dataset_A_manifest.csv","dataset_B_manifest.csv","dataset_C_manifest.csv",
      "property_distribution.md","training_task_reconstruction.md","pretraining_finetuning_design.md",
      "algorithm_recommendations.md","decision.md",
    )
    for name in report_names:
        assert (HERE/"reports"/("P26_"+name)).stat().st_size
    print(f"DELIVERABLES={len(report_names)}/{len(report_names)}")
    pa=HERE/"reports/P26_dataset_A_manifest.csv"
    pb=HERE/"reports/P26_dataset_B_manifest.csv"
    pc=HERE/"reports/P26_dataset_C_manifest.csv"
    a,b=rows(pa),rows(pb)
    sources=rows(HERE/"reports/P26_data_provenance.csv")
    assert len({r["Dataset_ID"] for r in sources})==len(sources)
    for r in sources:
        if r["SHA256"]:
            p=ROOT/r["Local_Path"]
            assert p.stat().st_size==int(r["Bytes"]) and digest(p)==r["SHA256"],r["Dataset_ID"]
    print(f"PROVENANCE_ROWS={len(sources)}; BYTES_AND_SHA_VERIFIED")
    ac=Counter(r["Split"] for r in a)
    assert dict(ac)=={"train":1903,"val":238,"test":238}
    assert all(text_sha(r["CIF"])==r["CIF_SHA256"] and r["Eligible_Method_Strict"]=="false" for r in a)
    assert all(r["Native_Sequence_Check"]=="PASS" and r["Compatible_183_415"]=="True" for r in b)
    assert len({r["SLICES"] for r in b})==len({r["Group_ID"] for r in b})==len(b)==24668
    assert len(set(r["SLICES"] for r in a if r["Split"]!="train") & set(r["SLICES"] for r in b))==0
    with (ROOT/"repositories/SLICES/data/mp20/train.csv").open(newline="") as f:
        mt=list(csv.DictReader(f))
    frozen=load(ROOT/"data/raw/cifs_filtered.json")
    for r in b:
        ix=int(r["Source_Row_0Based"])
        if r["Structure_ID"].startswith("M:"):
            source=mt[ix]
            assert r["Source_Material_ID"]==source["material_id"]
        else:
            source=frozen[ix]
        assert text_sha(source["cif"])==r["Source_CIF_SHA256"]
    ledger={r["Frozen_Row"]:r["Status"] for r in rows(HERE/"data/p26_legacy_training_screen.csv")}
    with pc.open(newline="") as h:
        tags=Counter()
        unique=set()
        for r in csv.DictReader(h):
            k=(r["Dataset_ID"],r["row_id"])
            assert k not in unique and r["admission"]=="AUDIT_ONLY"
            unique.add(k)
            tags[r["Dataset_ID"]]+=1
            if r["Dataset_ID"]=="P26-FROZEN-DEV-v1":
                assert ledger[r["row_id"].split(":")[-1]]=="HOLD_OUTSIDE_P26_TRAINING"
    assert dict(tags)==load(HERE/"data/quarantine_summary.json")["counts"]
    assert sum(tags.values())==284473
    print(f"A={dict(ac)}; PILOT_GROUPS={sum(x=='ALLOW_ENGINEERING_PILOT_ONLY' for x in ledger.values())}; B={len(b)}; C={sum(tags.values())}")
    candidates=(HERE/"README.md",*sorted((HERE/"reports").glob("*.md")))
    # Validate relative references only; pinned upstream links are recorded separately.
    for md in candidates:
        for ref in re.findall(r"\]\(([^()]+)\)",md.read_text()):
            if ref.startswith(("https://","http://","#")):
                continue
            path=ref.split("#",1)[0]
            assert (md.parent/path).exists(),(md,ref)
    print("RELATIVE_REPORT_LINKS=PASS")


if __name__=="__main__":
    main()
