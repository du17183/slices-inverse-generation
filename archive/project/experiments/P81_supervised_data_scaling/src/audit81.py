"""Audit the provenance of the legacy mini and the sealed MP-20 additions."""
from collections import Counter
import math

from common81 import MP,OUT,P26,P27,ROOT,fields,read,save_csv,sha,textsha

mini=ROOT/"repositories/SLICES-v4.0.2/MatterGPT/raw_mp20_dataset_mini.csv"
src={r["material_id"]:r for p in ("train","val","test") for r in fields(MP/f"{p}.csv")}
mi=fields(mini)
assert len(mi)==len({x["material_id"] for x in mi})==2573
attrs=("formation_energy_per_atom","band_gap")
for r in mi:
    s=src[r["material_id"]]
    assert all(math.isfinite(float(r[k])) and abs(float(r[k])-float(s[k]))<1e-10 for k in attrs)
    assert textsha(r["cif"])==textsha(s["cif"])

dev=P26/"data/development_to_mp20.csv"
match=fields(dev)
assert len(match)==len(read(ROOT/"data/raw/cifs_filtered.json"))==2383
assert all(r["two_way_matches"]=="1" and r["same_source_CIF_rows"] for r in match)
covered={r["matched_MPID"] for r in match}
assert len(covered)==2383
screen=P26/"data/p26_legacy_training_screen.csv"
legacy=fields(screen)
assert Counter(r["Status"] for r in legacy).total()==1903
train=fields(P27/"data_manifest/A_train.csv")
assert {r["Group_ID"] for r in train}=={r["Group_ID"] for r in legacy if r["Status"]=="ALLOW_ENGINEERING_PILOT_ONLY"}

audit=[dict(mini_line_zero_based=i,material_id=r["material_id"],cif_sha256=textsha(r["cif"]),
            formation_energy_per_atom=r["formation_energy_per_atom"],band_gap=r["band_gap"],
            reason="NOT_IN_HISTORICAL_CIFS_FILTERED; INDIVIDUAL_EXCLUSION_REASON_UNVERIFIED")
       for i,r in enumerate(mi) if r["material_id"] not in covered]
assert len(audit)==190
save_csv(OUT/"manifests/legacy_mini_unlinked.csv",audit)

paths=[mini,dev,screen,ROOT/"data/raw/cifs_filtered.json",ROOT/"data/metadata/dataset_audit.json",
       ROOT/"data/splits/split_manifest_v2.json",P27/"data_manifest/A_train.csv"]
(OUT/"manifests/legacy_lineage.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in paths))
print("MINI",len(mi),"both labels",len(mi),"aligned",len(match),"not recovered as historical sequence",len(audit))
print("LEGACY",Counter((r["Status"],r["Reason"]) for r in legacy))
