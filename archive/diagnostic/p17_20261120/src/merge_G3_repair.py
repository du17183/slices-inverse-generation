"""Preserve the first C attempt and merge only the originally failed G3 arm."""
import csv
from pathlib import Path
from shutil import copy2

from geometry_common import OUT, ROOT, write_csv


def load(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def main():
    c=OUT/"symmetry_fitting_ablation.csv"
    pilot=load(c)
    g3=load(OUT/"G3_repair_ablation.csv")
    previous=[r for r in pilot if r["arm"]=="G3"]
    assert len(pilot)==80 and len(g3)==len(previous)==20
    assert {r["candidate_id"] for r in previous}=={r["candidate_id"] for r in g3}
    assert {r["arm"] for r in g3}=={"G3"}
    assert all(r["status"]=="FAIL" and "lower bounds" in r["error"] for r in previous)
    existing=[r for r in pilot if r["arm"]!="G3"]
    lookup={r["candidate_id"]:r for r in g3}
    updated=[lookup[r["candidate_id"]] if r["arm"]=="G3" else r for r in pilot]
    assert [r for r in updated if r["arm"]!="G3"]==existing
    preserved=[c, OUT/"symmetry_fitting_ablation_decision.json", ROOT/"reports/P17C_symmetry_constrained_fitting.md"]
    for p in preserved:
        backup=p.with_name(p.stem+"_attempt001"+p.suffix)
        if backup.exists():
            raise RuntimeError(f"archive already exists: {backup}")
    for p in preserved:
        copy2(p,p.with_name(p.stem+"_attempt001"+p.suffix))
    temporary=c.with_suffix(".replacement")
    write_csv(temporary,updated)
    temporary.replace(c)
    for p in preserved[1:]:
        p.unlink()
    print("Repaired G3 rows only. First C result, decision and report archived.")


if __name__=="__main__":
    main()
