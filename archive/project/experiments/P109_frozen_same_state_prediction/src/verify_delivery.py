"""Check artifact integrity and recount fitted-free P109 evidence."""
from collections import Counter
from pathlib import Path
import re
import numpy as np
from p109io import *

def main():
    p=check_protocol()
    lock=read(M/"pair_lock.json")
    manifest=read(M/"historical.json")
    assert manifest["strict_reusable_pairs"]==0 and manifest["p38_vectors"]==62529
    assert all(sha(r["path"])==r["sha256"] for r in manifest["p38_files"])
    assert all(sha(r["path"])==r["sha256"] for r in lock["manifest_inputs"])
    aa=set()
    summaries={}
    for scope in ("pilot","test"):
        a=read(M/f"{scope}_pairs.json")
        accepted={r["structure_sha256"] for r in a}
        assert len(accepted)==len(a) and not aa&accepted
        aa.update(accepted)
        run=read(D/f"{scope}_run.json")
        s=read(D/f"{scope}_summary.json")
        fold=D/f"{scope}_chunks"
        assert p==run["protocol_sha256"]==s["protocol_sha256"]
        assert run["checkpoint_sha256"]==lock["checkpoint"]["checkpoint_sha256"]
        assert run["generated_requests"]==run["optimization_steps"]==run["backward_calls"]==0
        assert run["cpu_rng_unchanged"]
        dataset=D/f"{scope}_logits.npz"
        assert sha(dataset)==s["logits_sha256"]==run["logits_sha256"]
        assert sha(M/f"{scope}_pairs.json")==lock["planned"][scope]["sha256"]
        with np.load(dataset,allow_pickle=False) as arr:
            data=arr["logits"]
            assert data.shape==(len(a),4,183) and data.dtype==np.float32
            assert arr["group_id"].tolist()==[r["group_id"] for r in a]
            assert np.array_equal(data[:,0],data[:,1]) and np.isfinite(data).all()
            assert len(list(fold.glob("*.npz")))==len(run["batches"])
            indexes=[]
            for i,rec in enumerate(run["batches"]):
                path=fold/f"chunk_{i:04d}.npz"
                assert sha(path)==rec["sha256"]
                with np.load(path,allow_pickle=False) as part:
                    assert np.array_equal(data[part["indices"]],part["logits"])
                    assert [a[j]["group_id"] for j in part["indices"]]==rec["ids"]
                    indexes.extend(part["indices"].tolist())
            assert sorted(indexes)==list(range(len(a)))
        assert s["above_practical_threshold"] and s["negative_control_pass"]
        summaries[scope]=dict(structures=len(a),rows=run["positions"],batches=run["steps"],wall_s=run["total_wall_s"])
    assert summaries["pilot"]["structures"]==256 and summaries["test"]["structures"]==237
    b2=read(B/"gpu_lease.json")
    assert b2["status"]=="PASS" and b2["release_pass"]
    assert read(B/"device_completion.json")["formal_checked"]==1440
    prior={r["request_id"]:r for r in read(P107/"generated/formal/rep1/B0/requests.json")}
    assert len(prior)==240
    for case in sorted(B.glob("formal_rep*_B[02].json")):
        cand=read(case)
        assert len(cand)==240
        for r in cand:
            h=prior[r["request_id"]]
            assert (h["rng_seed"],h["condition"],h["target_system"])==(r["rng"],r["condition"],r["target_system"])
    controls=rows(B/"smoke_equivalence.csv")
    assert len(controls)==20 and all(r["equivalent"]=="True" for r in controls)
    trace=read(B/"raw_trace/lease.json")
    seconds=b2["gpu_seconds"]+trace.get("gpu_seconds",0.)
    traces={}
    if trace["status"]=="PASS":
        logged=read(B/"raw_trace/identity.json")
        assert logged["checkpoint_sha256"]==lock["checkpoint"]["checkpoint_sha256"]
        assert logged["acceptance_passes"]==240
        for arm,row in logged["raw_trace"].items():
            assert sha(HERE/row["path"])==row["sha256"]
            with np.load(HERE/row["path"],allow_pickle=False) as t:
                z=t["logits"]
                assert list(z.shape)==row["shape"] and z.dtype==np.float32 and np.isfinite(z).all()
                assert len(set(t["request_index"]))==240 and len(z)==len(t["position"])
                traces[arm]=len(z)
        assert trace["release_pass"]
    p96=read(B/"endpoint_replay_summary.json") if (B/"endpoint_replay_summary.json").exists() else None
    assert seconds<=1080
    for n in ("Historical_Data_Audit","Paired_Prediction_Protocol","Pilot_Results","Drift_Analysis","B2_GPU_Acceptance","GO_STOP_Decision"):
        assert (R/f"P109_{n}.md").is_file()
    for path in [HERE/"README.md",*R.glob("*.md")]:
        for link in re.findall(r"\]\(([^ )]+)\)",path.read_text()):
            if "://" not in link and not link.startswith("#") and link not in {"SHA256SUMS","manifests/delivery_verification.json"}:
                assert (path.parent/link.split("#",1)[0]).exists(),(path,link)
    save(M/"delivery_verification.json",dict(status="PASS",science_decision="CONDITIONAL_GO",science_gpu_h=0,
        data=summaries,scientific_within_same_state_generation=0,scientific_training_steps=0,
        b2_gpu_h=seconds/3600,b2_released=b2["release_pass"] and trace.get("release_pass",True),
        b2_raw_trace=trace["status"],b2_replay=p96["status"] if p96 else "NOT_MEASURED",
        b2_raw_logits_rows=traces,source_protocol_sha256=p))

if __name__=="__main__":main()
