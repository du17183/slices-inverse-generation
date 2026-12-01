"""Admit complete blocks at a transport interruption, with immutable old evidence."""
import ast
import re
from core113 import *


def seal():
    old=M/"test_lease.json"
    stopped=read(old)
    assert stopped["status"]=="STOP" and stopped["device_released"]
    assert stopped["reason"].startswith("TimeoutExpired") and "nvidia-smi" in stopped["reason"]
    root=D/"test"
    assert not (root/"generated.json").exists()
    blocks={}
    for line in (L/"test_gpu.log").read_text().splitlines():
        match=re.fullmatch(r"test (\d+) (\S+) (\d+) (\d+\.\d+) (.+)",line)
        if match is None:
            continue
        seed,arm,ends,seconds,parity=match.groups()
        stop=int(ends)
        assert stop%208==0 and arm in ARMS and int(seed) in SEEDS
        begin=stop-208
        label=f"{seed}_{arm}_{begin:04d}"
        tag=root/label
        files=[tag.with_suffix(".json"),tag.with_name(label+"_iterations.csv")]
        if begin==0:
            files.append(tag.with_suffix(".npz"))
        assert all(f.is_file() for f in files)
        data=read(files[0])
        assert len(data)==208 and {q["training_seed"] for q in data}=={int(seed)} and {q["method"] for q in data}=={arm}
        blocks[label]=dict(n=208, parity=ast.literal_eval(parity), sampling_seconds=float(seconds),
                    files={f.name:sha(f) for f in files}, recovery="original completed block; active sampling clock rounded to .01s")
    assert len(blocks)*208==2288
    assert {r.name for r in root.glob("*_iterations.csv")}=={
        f for b in blocks.values() for f in b["files"] if f.endswith("_iterations.csv")}
    probes={}
    for path in root.glob("*_teacher.json"):
        peer=path.with_suffix(".npz")
        assert len(read(path))==104 and peer.is_file()
        probes[path.stem]=dict(n=len(read(path)),sha256=sha(peer),json_sha256=sha(path),seconds=None)
    assert tuple(sorted(probes))==("9301_K2_teacher","9301_MLE_teacher")
    save(M/"test_recovery_lock.json",dict(reason=stopped["reason"], original_test_lease_sha256=sha(old),
         original_log_sha256=sha(L/"test_gpu.log"),gpu=stopped["card"], original_complete=len(blocks)*208,
         blocks=blocks, probes=probes, keep_existing_complete_blocks=True,
         training_or_policy_changed=False, evaluation_before_resume=False))
    print("Sealed",len(blocks)*208,"already persisted formal requests on",stopped["card"]["uuid"])


def finish():
    a=read(M/"test_lease.json")
    b=read(M/"test_continuation_lease.json")
    p=read(M/"pilot_lease.json")
    g=read(D/"test/generation_receipt.json")
    assert a["device_released"] and b["device_released"]
    assert a["card"]["uuid"]==b["card"]["uuid"]
    assert p["seconds"]+a["seconds"]+b["seconds"]<=3600
    assert b["status"]==g["status"]=="PASS" and g["requests"]==9984
    save(M/"test_completed_lease.json",b|dict(seconds=a["seconds"]+b["seconds"], gpu_h=a["gpu_h"]+b["gpu_h"],
         begin=a["begin"],attempts=["test_lease.json","test_continuation_lease.json"],
         raw_stopped_gpu_h=a["gpu_h"], recovery_gpu_h=b["gpu_h"],
         original_saved_requests=read(M/"test_recovery_lock.json")["original_complete"]))


if __name__=="__main__":
    import sys
    {"seal":seal,"finish":finish}[sys.argv[1]]()
