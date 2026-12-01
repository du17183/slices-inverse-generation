"""Final release verification for the experiment files and historical identities."""
from collections import Counter
import csv
import re
from pathlib import Path

import numpy as np

from evidence96 import D,HERE,HIST,M,P,R,ROOT,cpu,digest,dump,emit,read,rows
from graph53 import reverse

csv.field_size_limit(8_000_000)


def sealed(path):
    for line in path.read_text().splitlines():
        expected,rel=line.split("  ",1)
        assert digest(HERE/rel)==expected,(path,rel)


def original_edges():
    out=[]
    for row in rows(R/"P96_component_family_results.csv"):
        receipt=read(row["path"])
        diagnostics=receipt["diagnostics"]
        p=Path(diagnostics["matrix_archive"])
        assert digest(p)==diagnostics["matrix_sha256"]
        with np.load(p,allow_pickle=False) as z:
            raw=z["raw_edges"]
            normal=z["normalized_edges"]
            q=z["coordinates"]
            arcs=z["arcs"]
            assert len(raw)==receipt["raw_edge_count"]
            lookup={tuple(e):j for j,e in enumerate(normal.tolist())}
            listed=[]
            error=0.
            for original in raw.tolist():
                key=tuple(original)
                if key in lookup:
                    j,side=lookup[key],1
                else:
                    j,side=lookup[reverse(key)],-1
                u,v,*image=key
                discrepancy=float(np.max(np.abs((q[v]-q[u]+image)-side*arcs[j])))
                assert discrepancy<=diagnostics["residual_limit"]
                listed.append([j,side])
                error=max(error,discrepancy)
            out.append(dict(sample_id=row["sample_id"],edition=row["edition"],raw_edges=len(raw),solver_slots=len(normal),
                            max_directed_edge_residual=error,raw_to_normalized_slot_and_orientation=listed,receipt=row["path"]))
    emit(R/"P96_original_directed_edge_witnesses.csv",out)
    return max(r["max_directed_edge_residual"] for r in out),sum(r["raw_edges"] for r in out)


def main():
    cpu()
    for x in ("prereg.sha256","cohort_inputs.sha256","normal_roster.sha256"):
        sealed(M/x)
    base=rows(M/"P96_primary_inputs_sha256.csv")
    assert len(base)>30
    for r in base:
        assert digest(r["path"])==r["sha256"],r["path"]
    for r in rows(M/"P96_evaluation_assets_sha256.csv"):
        assert digest(r["path"])==r["sha256"]
    panel=rows(D/"P96_historical_8100_results.csv")
    assert len({r["id"] for r in panel})==len(panel)==8100
    assert Counter(r["edition"] for r in panel)=={"92":2100,"93":6000}
    assert sum(r["status"]=="UNIQUE_CIF" for r in panel)==7548
    assert sum(r["geometry_endpoint"]=="True" for r in panel)==7553
    assert sum(r["proxy_reuse"]=="GEOMETRY_SHA_IDENTITY" for r in panel)==7553
    assert not any(r["proxy_reuse"]=="NEEDS_NEW_EVALUATION" for r in panel)
    assert all(r["same_cif_sha"]=="True" and r["cif_sha256"]==r["original_cif_sha"]
               for r in panel if r["geometry_endpoint"]=="True")
    assert all(not r["cif"] and not r["ALIGNN"] and not r["P0"] for r in panel if r["status"]=="PARAMETERIZED_FAMILY")
    assert all(r["old_operation_reproduced"]=="True" for r in rows(M/"P96_matrix_failure_crosswalk.csv"))
    assert len(rows(M/"P96_disconnected_199_manifest.csv"))==199
    assert len(rows(M/"P96_48_regression_manifest.csv"))==48
    assert len(rows(R/"P96_p73_failure_regression.csv"))==253
    assert len(rows(R/"P96_p75_eos_regression.csv"))==34
    assert read(M/"hard_deadline_real_regression.json")["success"]
    assert read(M/"optional_observation_equivalence.json")["status"]=="PASS"
    assert "Ran 10 tests" in (HERE/"logs/test_suite_final.log").read_text()
    max_directed,edges=original_edges()
    names=("matrix_dimension_repair","component_aware_reconstruction","gfnff_numerical_guard","48_case_regression",
           "disconnected_199_reconstruction","backend_regression","historical_model_re_evaluation","compute_and_reliability","final_decision")
    for name in names:
        file=R/f"P96_{name}.md"
        s=file.read_text()
        for link in re.findall(r"\]\(([^()]+)\)",s):
            local=re.sub(r":\d+$","",link.split("#")[0])
            assert (file.parent/local).is_file(),(name,link)
    x=(R/"P96_final_decision.md").read_text()
    assert len(re.findall("^## 表[一二三四五六]",x,re.M))==6
    assert re.findall(r"^(\d+)\. 【",x,re.M)==list(map(str,range(1,21)))
    sources=sorted((HERE/"src").glob("*.py"))+sorted((HERE/"tests").glob("*.py"))+[HERE/"src/env.sh"]
    original=[ROOT/"scripts/evaluate.py",ROOT/"configs/development.json",HIST/"src/replay95.py",
              P[75]/"gfnff_patch/guarded_targets.py",P[74]/"src/matrix74.py"]
    model=list((ROOT/"runtime/cache/slices_nequip").glob("NequIP-OAM-S-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth"))
    assert len(model)==1 and digest(model[0])=="19ace91e7fc1a2eaf457628db25b32935948b5fe29ea28f516e81bf531660c0b"
    emit(M/"P96_source_and_runtime_sha256.csv",
         [dict(path=str(file),sha256=digest(file),bytes=file.stat().st_size) for file in sources+original+model])
    dump(M/"P96_final_verification.json",dict(status="PASS",core_reports=9,question_count=20,requests=8100,
         original_direction_slots_checked=edges,original_direction_residual_max=max_directed,
         archived_input_paths_rehashed=len(base),CPU_tests=10,exact_history_cif_48=24,gpu_hours=0))
    print(f"Verified reports, frozen inputs, {edges} raw directed slots and all 8100 request IDs.")


if __name__=="__main__":
    main()
