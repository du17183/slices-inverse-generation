"""Independent delivery checks for archived native acceptance and each matrix witness."""
from collections import Counter
from contextlib import redirect_stdout,redirect_stderr
import io
import re
import time

import numpy as np
from common74 import *
from common73 import vocabularies
from constraints import Grammar
from validators74 import accept
from history74 import original_inputs


def native_recheck():
    host()
    start=time.monotonic()
    g=Grammar(vocabularies()[0])
    hist=read(H/"periodic_graph/disconnected_145.json")
    audit,gen,out=original_inputs()
    tests=[]
    for r in hist:
        sid=r["sample_id"]
        raw=gen[sid]
        truth=out[sid]
        assert raw["token_ids"]==r["raw_token_ids"]
        assert raw["slices"]==truth["slices"]==r["original_slices"]
        assert audit[sid]["original_status"]=="RECONSTRUCTION_FAIL"
        assert truth["native_graph_ok"] and truth.get("structure_json") is None
        check=accept(g,truth["slices"],raw["rng_seed"]+raw["candidate_id"])
        assert check["passed"]
        tests.append(dict(sample_id=sid,**check))
    write("reconstruction/native_recheck_145.json",dict(n=len(tests),elapsed=time.monotonic()-start,tests=tests))


def delivery():
    host()
    user=(H/"manifests/user_protocol.md").read_text()
    names=re.findall(r"^\d+\. `(reports/P74_[^\x60]+)`$",user,re.M)
    assert len(names)==31 and all((H/x).stat().st_size>0 for x in names)
    report=(H/"reports/P74_final_decision.md").read_text()
    assert [int(i) for i in re.findall(r"^(\d+)\. ",report,re.M)]==list(range(1,31))
    for path in [H/"README.md",*(H/"reports").glob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)",path.read_text()):
            target=link.split("#")[0]
            if "://" in target or target=="SHA256SUMS":continue
            assert (path.parent/target).is_file(),(path,link)
    hist=read(H/"periodic_graph/disconnected_145.json")
    assert len({r["sample_id"] for r in hist})==145
    n=Counter(r["historical_group"] for r in hist)
    assert n=={"MATRIX_EXCEPTION":142,"UPSTREAM_OTHER":3}
    for r in hist:
        with np.load(H/r["matrices"],allow_pickle=False) as z:
            m,n=z["incidence"].shape
            c=r["matrix_components"]
            assert z["component_indicator_basis"].shape==(n,c)
            assert np.all(z["incidence"]@z["component_indicator_basis"]==0)
            assert np.array_equal(z["arc_matrix"],np.vstack((z["cycle"],z["cocycle"])))
            assert z["arc_matrix"].shape==(m,m) and z["original_rhs"].shape==(m+c-1,3)
            assert np.allclose(z["arc_matrix"]@z["within_component_arcs"],z["proof_rhs"])
            assert r["rank_deficit_vs_connected"]==c-1
        for role in ("original_generation","original_outcome","worker_log"):
            item=r[role]
            assert sha(Path(item["path"]))==item["sha256"]
    assert read(H/"reconstruction/native_recheck_145.json")["n"]==145
    assert len(read(H/"synthetic_tests/results.json")["cases"])==7
    assert len(read(H/"reconstruction/connected_controls.json"))==145
    assert len(read(H/"reconstruction/component_coordinate_families.json"))==145
    assert len(read(H/"eos_replay/34_trajectories.json"))==34
    assert len(read(H/"graph_validation/44_graphs.json"))==44
    print("PASS 31 deliverables, 30 final questions and verified local links")
    print("PASS 145 matrix/identity checks, 145 matched controls, 7 synthetic fixtures, 44 graph rejections and 34 EOS replays")


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--native":
        native_recheck()
    else:
        delivery()
