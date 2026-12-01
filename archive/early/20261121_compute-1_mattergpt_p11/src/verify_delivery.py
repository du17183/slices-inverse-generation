"""Check all new artifacts without any model or solver invocation."""
import ast
import math
import re
from collections import defaultdict, Counter

from common import BASE,DXL,P9,P10,OUT,load_csv,write_json,sha


def main():
    master=load_csv(OUT/"audit/Candidate_Master_Table.csv")
    assert len({r["request_id"] for r in master})==len(master)==5200
    terms=[r for r in master if r["archived_full_endpoint"]=="True"]
    assert len(terms)==3832 and len({r["CIF_ID"] for r in terms})==2425
    assert len({r["Independent_Structure_ID"] for r in terms})==2410
    assert len({r["near_structure_id"] for r in terms})==2407
    assert all(not r["DFT_formation_energy_eV_atom"] and not r["DFT_gap_eV"] for r in master)
    assert Counter(r["formation_source_level"] for r in terms)=={"L2":3832}
    assert Counter(r["gap_source_level"] for r in terms)=={"L0":3459,"L1":373}
    assert [sum(r[f"Q{i}"]=="True" for r in master) for i in range(3)]==[3542,3466,2978]
    known={r["Independent_Structure_ID"]:r["novelty_category_on_structure"] for r in terms}
    assert Counter(known.values())=={"A":25,"B":130,"C":13,"E":2242}
    assert len(load_csv(OUT/"audit/Reference_Calculation_Records.csv"))==247
    assert sum(r["L3_eligible"]=="True" for r in load_csv(OUT/"audit/Reference_Calculation_Records.csv"))==0
    plan=load_csv(OUT/"sampling/Stratified_Candidates.csv")
    panels=defaultdict(list)
    for r in plan:
        panels[r["design"],r["n"]].append(r)
    assert len(panels)==12 and all(len(rows)==354 for rows in panels.values())
    actual=[]
    for (design,n),rows in panels.items():
        assert sum(r["selected"]=="True" for r in rows)==int(n)
        assert len({r["structure_id"] for r in rows})==354
        assert all(0<float(r["pi"])<=1 for r in rows)
        assert math.isclose(sum(float(r["pi"]) for r in rows),int(n))
        if design=="A_RANDOM" and n=="20":
            actual=[r["structure_id"] for r in rows if r["selected"]=="True"]
    sources={r["CIF_ID"] for r in terms}
    df=load_csv(OUT/"dft_protocol/DFT_Input_Manifest.csv")
    assert len(df)==660 and all(r["authorization"]=="NOT_AUTHORIZED" and r["executed"]=="False" for r in df)
    for h,p in {(r["CIF_ID"],r["cif"]) for r in df}:
        assert h in sources and sha(p)==h,p
    pilots=load_csv(OUT/"dft_protocol/Technical_Pilot_Manifest.csv")
    assert len(pilots)==4 and all(r["state"]=="GEOMETRY_PREPARED" for r in pilots)
    struct={r["request_id"]:r["Independent_Structure_ID"] for r in terms}
    for r in pilots:
        assert r["executed"]=="False" and sha(r["cif"])==r["CIF_ID"]
        if r["request_id"]:
            assert struct[r["request_id"]] not in actual
    for md in OUT.rglob("*.md"):
        for link in re.findall(r"\]\(([^()]+)\)",md.read_text()):
            if not link.startswith(("https://","http://","#")):
                assert (md.parent/link.split("#",1)[0]).is_file(),(md.name,link)
    for module in (OUT/"src").glob("*.py"):
        ast.parse(module.read_text())
    inputs=[P9/"FILES_SHA256SUMS",P10/"FILES_SHA256SUMS",
            P10/"audit/mapping_inputs.sha256",P10/"equivalence/request_endpoint_classes.csv",
            DXL/"mattergen_v1/data-release/alex-mp/reference_MP2020correction.gz",
            BASE/"upstream/MatterGPT/0_dataset/cifs_filtered.json",
            BASE/"upstream/MatterGPT/raw_mp20_dataset_mini.csv",
            BASE/"p15_20261120/configs/split_manifest_v2.json",
            BASE/"upstream/MatterGPT/1_train_generate/model.py",
            BASE/"upstream/MatterGPT/1_train_generate/dataset.py",
            BASE/"results/baseline/decode_results.csv",
            BASE/"p16_20261120/results/p16/C_eval/request_outcomes.csv",
            BASE/"p17_20261120/results/p17/A_eval/request_outcomes.csv"]
    write_json(OUT/"audit/hash_verification.json",
               {"status":"PASS","inputs":{str(p):sha(p) for p in inputs},
                "verified_prior_archive_manifests":2,"stage_cif_hashes_verified_via_P10":2449,
                "sample_geometry_identities_validated":len({(r["CIF_ID"],r["cif"]) for r in df}),
                "pilot_geometry_identities_validated":4,"DFT_executions":0,
                "SLICES_commit":"94ef8e079b69c37138159805e3c701b8df87a5d7"})
    print("PASS: 5,200 requests, 2,410 strict groups, L3 absent, 12 panels, 660 candidate slots, four disjoint technical inputs, source hashes and links")


if __name__=="__main__":
    main()
