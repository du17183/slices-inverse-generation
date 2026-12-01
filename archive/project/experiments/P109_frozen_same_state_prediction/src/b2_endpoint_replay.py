"""Replay the verified formal endpoint panel once through the frozen P96 CPU pipeline."""
import os
import socket
import sys
from pathlib import Path
from p109io import *
from b2_acceptance import same

def main():
    if socket.gethostname().split(".")[0]!="compute-2" or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("The endpoint phase runs on compute-2 CPU")
    if read(B/"gpu_lease.json")["status"]!="PASS":raise ValueError("Independent GPU parity must pass first")
    root=B/"endpoint_replay_002"
    Path(os.environ["SLICES_MODEL_CACHE"]).mkdir(parents=True,exist_ok=True)
    if root.exists():raise FileExistsError(root)
    timings=rows(B/"formal_timings.csv")
    assert len(timings)==6 and all(r["historical_differences"]=="[]" for r in timings)
    path=P107/"generated/formal/rep1/B0/requests.json"
    hist=read(path)
    assert sha(path)==read(M/"b2_execution_lock.json")["historical_endpoints_sha256"]
    histmap={r["request_id"]:r for r in hist}
    for ix in range(3):
        objects=[]
        for method in ("B0","B2"):
            panel=read(B/f"formal_rep{ix}_{method}.json")
            assert not same(hist,panel)
            objects.append(panel)
        assert not same(*objects)
        # Legacy P96 names for a request already checked under the formal RNG/ID contract.
        panel=[r|dict(sample_id=histmap[r["request_id"]]["sample_id"],rng_seed=r["rng"]) for r in objects[0]]
        q=root/"generated/formal"/f"rep{ix}"/"B0"/"requests.json"
        q.parent.mkdir(parents=True)
        save(q,panel)
    (root/"manifests").mkdir()
    save(root/"manifests/formal_result.json",dict(status="PASS",scope="P109 B0/B2 exact formal P107 identity"))
    import offline_structure as native
    native.HERE=root
    native.MANIFEST=root/"manifests"
    native.main()
    summary=read(root/"manifests/structural_result.json")
    baseline=read(P107/"manifests/structural_result.json")
    reread=read(root/"cif/structural_results.json")
    past=read(P107/"cif/structural_results.json")
    assert len(past)==len(reread)==240
    pmap={r["request_id"]:r for r in past}
    dif=[dict(request_id=r["request_id"],now=r["status"],old=pmap[r["request_id"]]["status"])
         for r in reread if r["status"]!=pmap[r["request_id"]]["status"]]
    differing_cif=[r["request_id"] for r in reread if r["status"]=="UNIQUE_CIF" and
                   r["cif_sha256"]!=pmap[r["request_id"]]["cif_sha256"]]
    save(B/"endpoint_replay_summary.json",dict(status="PASS" if not dif else "P96_STATUS_CHANGED",measured=summary,
        reference=baseline,status_differences=dif,differing_cif_sha=differing_cif,
        reused_one_common_readout_reason="Current B0 and B2 token/source receipts are identical per request.",
        source_sha256=sha(Path(native.__file__))))
    print("MEASURED",summary,"status differences",len(dif),"CIF SHA differences",len(differing_cif),flush=True)

if __name__=="__main__":main()
