"""Screen frozen legacy label train rows against the stricter P26 B exclusions."""
from collections import Counter
from io26 import HERE,csv_out,json_out,rows,CONTRACT


def main():
    used={r["Group_ID"] for r in rows(HERE/"reports/P26_dataset_B_manifest.csv")}
    ledger={r["row_id"]:r["rejection"] for r in rows(HERE/"data/local_quarantine.csv")
            if r["row_id"].startswith("F:train:")}
    output=[]
    stats=Counter()
    bounds=CONTRACT["frozen_targets"]
    for r in rows(HERE/"reports/P26_dataset_A_manifest.csv"):
        if r["Split"]!="train":
            continue
        reason=ledger.get("F:train:"+r["Frozen_Row"],"")
        admit=r["Group_ID"] in used
        assert admit!=bool(reason)
        output.append(dict(Group_ID=r["Group_ID"],Frozen_Row=r["Frozen_Row"],Source_Material_ID=r["Source_Material_IDs"],
                          Status="ALLOW_ENGINEERING_PILOT_ONLY" if admit else "HOLD_OUTSIDE_P26_TRAINING",
                          Reason=reason or "STRUCTURE_CONTRACT_PASS_LEGACY_SNAPSHOT",Eligible_Method_Strict="false"))
        stats["not_screened_for_method_strict_admission"]+=1
        if not admit:
            stats[reason]+=1
            continue
        e=float(r["Formation_Energy_eV_per_atom"])
        gap=float(r["Band_Gap_eV"])
        ewin=abs(e-bounds["eform"])<=bounds["half_width_eform"]
        gwin=abs(gap-bounds["gap"])<=bounds["half_width_gap"]
        stats["pilot_eligible"]+=1
        stats["positive_gap"]+=gap>0
        stats["energy_window"]+=ewin
        stats["gap_window"]+=gwin
        stats["joint_window"]+=ewin and gwin
    assert stats["pilot_eligible"]==1847 and len(output)==1903
    csv_out("data/p26_legacy_training_screen.csv",output)
    json_out("data/p26_legacy_training_screen_summary.json",dict(stats))


if __name__=="__main__":
    main()
