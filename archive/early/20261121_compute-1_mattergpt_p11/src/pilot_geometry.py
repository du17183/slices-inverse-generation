"""Freeze technical pilot input identities without creating solver jobs."""
import lmdb
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from common import OUT,load_csv,write_csv,yes,sha
from structure_audit import ref_rows


def pilot_controls():
    db=lmdb.open(str(OUT/"runtime/reference.lmdb"),subdir=False,readonly=True,lock=False,readahead=False)
    controls=[]
    with db.begin() as txn:
        for idx,(formula,chem,sg) in enumerate((("Si","Si",227),("NaCl","Cl-Na",225)),1):
            entries,_=ref_rows(txn,formula,chem)
            installed=[]
            for k,digest,meta,structure in entries:
                if SpacegroupAnalyzer(structure,symprec=.1).get_space_group_number()==sg:
                    installed.append((k,digest,meta,structure))
            if not installed:
                controls.append({"pilot_id":f"control{idx}","role":"public_known_control","formula":formula,
                                 "state":"REFERENCE_MATCH_NOT_RECOVERED"})
                continue
            k,digest,m,s=min(installed,key=lambda x:(len(x[3]),x[0]))
            path=OUT/f"dft_protocol/pilot_{idx}_{formula}.cif"
            path.write_text(s.to(fmt="cif"))
            controls.append(dict(pilot_id=f"control{idx}",role="public_known_control",formula=formula,
                reference_entry_id=m.get("entry_id"),reference_lmdb_key=k,reference_lmdb_record_sha256=digest,
                nsites=len(s),chemical_system=chem,CIF_ID=sha(path),cif=str(path),state="GEOMETRY_PREPARED",
                point_of_control="workflow repeatability; no property is assigned to generated candidate"))
    db.close()
    return controls


def main():
    ledger=load_csv(OUT/"audit/Candidate_Master_Table.csv")
    primary={r["structure_id"] for r in load_csv(OUT/"dft_protocol/DFT_Input_Manifest.csv") if r["scope"]=="A_RANDOM:20"}
    pool=[]
    for r in ledger:
        if r["cohort"]!="historical_legacy_1000" or not yes(r["Q2"]) or not r["CIF_ID"]:
            continue
        if r["Independent_Structure_ID"] in primary or yes(r["high_Z"]) or yes(r["f_block"]):
            continue
        pool.append(r)
    rows=pilot_controls()
    for idx,transition in enumerate((False,True),1):
        r=min((r for r in pool if yes(r["transition_metal"])==transition),
              key=lambda r:(int(r["observed_nsites"]),r["request_id"]))
        rows.append(dict(pilot_id=f"historical{idx}",role="archived_generated_pilot",
            formula=r["reduced_formula"],request_id=r["request_id"],nsites=r["observed_nsites"],
            chemical_system=r["chemical_system"],CIF_ID=r["CIF_ID"],cif=r["final_cif"],
            membership_filter="Q2 pass; disjoint A20; low nsites only, no property scores used",
            state="GEOMETRY_PREPARED",point_of_control="wall time and reproducibility; outside primary panel"))
    for row in rows:
        row.update(authorization="NOT_AUTHORIZED",experiment_type="TECHNICAL_ONLY",solver_available=False,executed=False)
    write_csv(OUT/"dft_protocol/Technical_Pilot_Manifest.csv",rows)

if __name__=="__main__":
    main()
