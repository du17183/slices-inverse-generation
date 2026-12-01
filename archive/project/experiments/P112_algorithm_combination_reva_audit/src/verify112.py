"""Check the completed experiment without modifying the original experiments."""
from core112 import *
import numpy as np
def seal_check(file):
    for l in file.read_text().splitlines():
        h,p=l.split("  ",1);checked(H/p,h)
def stages():
    result={}
    for stage,number in (("test",7488),("reva",3744)):
        s=D/stage
        rr=read(s/"generation_receipt.json");checked(s/"generated.json",rr["generated_sha256"])
        a=read(s/"generated.json")
        e=read(s/"evaluation/work/endpoint_records.json")
        assert len(a)==len(e)==number and len(set(q["record_id"] for q in a))==number
        b={q["record_id"]:q for q in a}
        p={}
        paired=defaultdict(dict)
        k=8 if stage=="test" else 3
        for z in e:
            gid=z["row_id"]
            r=z["geometry"]
            assert gid in b and z["token_ids"]==b[gid]["token_ids"]
            if r["cif"]:
                try:v=p[r["cif"]]
                except KeyError:v=sha(r["cif"]);p[r["cif"]]=v
                assert v==r["cif_sha256"]
            paired[(z["sampling_seed"],z["target_id"],z["draw_index"])][z["policy"]]=z["rng"]
        assert len(paired)==104*3*k and all(len(q)==(3 if stage=="test" else 4) and len(set(q.values()))==1 for q in paired.values())
        for kind in ("p0","alignn"):
            ss=s/"evaluation/work"/kind
            cert=read(ss/"receipt.json")
            checked(ss/"predictions.jsonl",cert["predictions_sha"])
        mf=read(s/"metric_receipt.json")
        checked(s/"fingerprints.npz",mf["fp_sha"])
        assert mf["requests"]==number
        result[stage]=dict(requests=number,paired_random_identities=len(paired),verified_cif=len(p),metric_receipt=mf)
    return result
def reva():
    q=read(M/"reva_lock.json")
    checked(q["dataset"],q["dataset_sha"]);checked(q["weights"]["path"],q["weights"]["sha"])
    result=[]
    for sd in (11201,11202,11203):
        root=D/"models"/str(sd)
        rec=read(root/"receipt.json")
        assert rec["status"]=="PASS" and len({a["init_head_sha"] for a in rec["arms"]})==1
        for a in rec["arms"]:
            assert (a["steps"],a["training"]["tokens"])==(1250,5752002)
            checked(a["ckpt"],a["checkpoint_sha"])
            result.append(a["checkpoint_sha"])
    return result
def main():
    for p in ("prereg","reva_scope","reva_sources","historical_sources"):seal_check(M/(p+".sha256"))
    identity=read(M/"combination_lock.json")
    for p in identity["models"]:checked(p["path"],p["sha256"])
    assert read(M/"B2_CPU_gate.json")["status"]==read(M/"REVA_schedule_CPU_gate.json")["status"]=="PASS"
    result=stages()
    sho=reva()
    l=[read(p) for p in M.glob("*_lease.json")]
    gpu_s=sum(x["seconds"] for x in l)
    assert all(x["status"]=="PASS" and x["device_released"] for x in l)
    assert sum(x["seconds"] for x in l if x["stage"].startswith("combination"))<=3600
    assert sum(x["seconds"] for x in l if x["stage"].startswith("reva"))<=12600
    save(M/"delivery_verification.json",dict(status="PASS",stages=result,REVA_selected_checkpoint_shas=sho,gpu_h=gpu_s/3600,
         combination_status={k:v["verdict"] for k,v in read(D/"test/D4_decision.json").items()},
         reva={k:v["verdict"] for k,v in read(D/"reva/REVA_decision.json").items()}))
    print("P112 verification passed",gpu_s/3600,flush=True)
if __name__=="__main__":main()
