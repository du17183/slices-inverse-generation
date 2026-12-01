import csv
import re
import subprocess

import numpy as np

from io28 import HERE,ROOT,P27,P26,MODES,digest,read,rows

def main():
    assert len(list((HERE/"reports").glob("P28_*")))==12
    for folder,manifest in ((P27,"SHA256SUMS"),(P26,"SHA256SUMS"),(ROOT,"configs/inputs.sha256"),(HERE,"config/fudge_execution.sha256"),
                             (HERE,"config/pilot.sha256"),(HERE,"config/fudge_run.sha256"),(HERE,"config/candidate_policy.sha256")):
        subprocess.run(["sha256sum","--quiet","-c",manifest],cwd=folder,check=True)
    audit=rows(HERE/"p27_readout_reaudit/token_reconciliation.csv")
    assert len(audit)==len({r["sample_id"] for r in audit})==560
    assert sum(r["decoder"]=="C2" for r in audit)==280
    pool=read(HERE/"data/mbr_pool_enriched.json")
    intervals=rows(HERE/"data/candidate_proxy_intervals.csv")
    assert len(pool)==len(intervals)==len({r["sample_id"] for r in pool})==128
    assert [r["sample_id"] for r in pool]==[r["sample_id"] for r in intervals]
    for row in pool:
        f=ROOT/row["batch_source"]
        assert digest(f)==row["sample_file_sha256"]
        if row["cif"]:
            assert digest(ROOT/row["cif"])==row["cif_sha"] and digest(ROOT/row["endpoint_json"])==row["endpoint_json_sha"]
    for dec in MODES:
        m=np.load(HERE/"data"/f"{dec}_similarity.npy",allow_pickle=False)
        assert np.allclose(m,m.T) and np.all(m>=0) and np.all(m<=1) and np.all(np.diag(m)==1)
    methods=rows(HERE/"data/mbr_sets.csv")
    assert len(methods)==42
    for r in methods:
        n=int(r["k"])
        ids=set(r["sample_ids"].split("|"))
        allowed={k["sample_id"] for k in pool if k["arm"]==r["decoder"] and k["valid"]}
        assert len(ids)==n and ids<=allowed
    raw=read(HERE/"data/fudge_gpu/raw_samples.json")
    seen=read(HERE/"data/fudge_gpu/outcomes.json")
    assert len(raw)==len(seen)==len({r["sample_id"] for r in raw})==192
    assert {r["sample_id"] for r in raw}=={r["sample_id"] for r in seen}
    assert (HERE/"logs/fudge_gpu_exit.txt").read_text().strip()=="0"
    assert (HERE/"logs/fudge_gpu_processes_after.txt").read_text().strip()==""
    assert [x.strip() for x in (HERE/"logs/fudge_gpu_end.txt").read_text().split(",")][-2:]==["0","0"]
    for file in (HERE/"README.md",*(HERE/"reports").glob("*.md")):
        for ref in re.findall(r"\]\(([^()]+)\)",file.read_text()):
            if ref.startswith(("http://","https://","#")):
                continue
            target=ref.split("#")[0]
            assert (file.parent/target).exists() or target=="SHA256SUMS",(file,ref)
    print("P28 12/12 requested deliverables valid and all relative references resolve")
    print("P27 originals checked 560 distinct requests; original C2 reuse 280")
    print("FUDGE 192 distinct evaluated requests, H20 GPU release confirmed")
    print("DMBR 128 immutable pool inputs, 42 retained fixed-set comparisons")
    print("Historical P26/P27 SHA256 recheck and all method contracts passed")

if __name__=="__main__":
    main()
