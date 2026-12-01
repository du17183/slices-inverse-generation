"""Re-read the immutable source locks and all trace/endpoint identity indexes."""
from collections import Counter
import os
import re
import numpy as np
from io110 import *

def main():
    h=protocol()
    l=read(M/"plan.json")
    assert h==l["protocol_sha256"]
    assert sha(l["checkpoint_file"])==l["identity"]["checkpoint_sha256"]
    assert sha(l["source_vocabulary"])==l["identity"]["vocabulary_sha256"]
    assert sha(Q/"manifests/pair_lock.json")==l["P109_manifest_sha256"]
    assert sha(W/"manifests/P108_prefix_group_manifest.csv")==l["P108_prefix_manifest_sha256"]
    assert sha(l["bandgap_source"])==l["bandgap_source_sha256"]
    nt=read(D/"non_eos_summary.json")
    kg=read(M/"non_eos_lock.json")
    assert read(M/"non_eos_full_prompt_contract.json")["status"]=="PASS"
    counts={}
    for name,s in nt["panel"].items():
        f=H/s["raw_path"]
        assert sha(f)==s["raw_sha256"]
        with np.load(f,allow_pickle=False) as z:
            a=z["logits"]
            assert a.dtype==np.float32 and a.shape==(kg["panels"][name]["n"],3,183)
            assert np.array_equal(a[:,0],a[:,1])
    group_use=set()
    volumes={}
    for scope in ("pilot","test"):
        z=read(D/scope/"generation_receipt.json")
        f=M/f"{scope}_pairs.json"
        assert sha(f)==z["manifest_sha256"]==l["pairs"][scope]["sha256"]
        panel=read(f)
        hashes={r["structure_sha256"] for r in panel}
        assert len(hashes)==len(panel) and not group_use&hashes
        group_use.update(hashes)
        internal={r["group_id"]:r for r in panel}
        paths=z["resources"]
        seen=set()
        samples=read(D/scope/"generated.json")
        requests={r["row_id"]:r for r in samples}
        assert z["records"]==len(requests)==len(samples)
        positions=0
        for x in paths:
            p=H/x["path"]
            sr=H/x["records"]
            assert sha(p)==x["sha256"] and sha(sr)==x["records_sha256"]
            sd=read(sr)
            with np.load(p,allow_pickle=False) as d:
                a=d["logits"]
                assert list(a.shape)==x["logits_shape"] and a.dtype==np.float32
                assert np.isfinite(a).all() and d["row_id"].tolist()==[r["row_id"] for r in sd]
                pc=np.asarray(d["position"])
                nx=np.asarray(d["chosen_index"])
                for i,r in enumerate(sd):
                    order=(d["batch_index"]==i)
                    ids_=nx[order].tolist()
                    assert r["row_id"] not in seen and r==requests[r["row_id"]]
                    seen.add(r["row_id"])
                    rr=internal[r["group_id"]]
                    assert r["token_ids"]==rr[r["view"]]+r["suffix"]
                    assert r["condition"]==rr["condition"] and r["reconstruction_seed"]==rr["reconstruction_seed"]
                    assert [k for k in ids_ if k>=0]==r["suffix"]
                    assert pc[order].tolist()==list(range(r["position"],r["position"]+len(ids_)))
                positions+=len(a)
        assert seen==set(requests) and positions==z["raw_logits_rows"]
        props=read(D/scope/"property_records.json")
        assert len(props)==len(requests) and {r["row_id"] for r in props}==seen
        c={}
        for r in props:
            geo=r["geometry"]
            if geo["valid"]:
                assert geo["parsed"] and r["property"] is not None and r["property"]["structure_sha256"]==geo["structure_sha256"]
                c[geo["structure_json"]]=geo["structure_sha256"]
                c[geo["cif"]]=geo["cif_sha256"]
        assert all(sha(p)==h for p,h in c.items())
        volumes[scope]=dict(crystals=len(panel),requests=len(samples),raw_logits_rows=positions,verified_endpoint_files=len(c))
    decision=read(M/"decision.json")
    assert decision["protocol_sha256"]==h and decision["scientific_training"]==0
    for scope in ("pilot","test"):
        g=read(M/f"{scope}_gpu.json")
        assert g["status"]=="PASS" and g["released"]
    assert decision["gpu_hours"]<=.5
    for name in ("Historical_Audit","Free_Completion_Protocol","Generation_Results","Material_Quality_Analysis","NonEOS_Generalization","GO_STOP_Decision"):
        p=R/f"P110_{name}.md"
        for link in re.findall(r"\]\(([^ )]+)\)",p.read_text()):
            if "://" not in link:assert (p.parent/link).exists(),(p,link)
    save(M/"verification.json",dict(status="PASS",data=volumes,generation_training_updates=0,
         data_decision=decision["status"],gpu_h=decision["gpu_hours"],gpu_released=True,check_protocol=h))

if __name__=="__main__":main()
