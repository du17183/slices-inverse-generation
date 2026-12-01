"""Freeze native/historical identities without executing their writers."""
import importlib.metadata as md
import platform
import shutil
import subprocess
import sys

from common8 import P8,P7,P6,P0,UPSTREAM,filehash,write_json


def cmd(*a):
    return subprocess.check_output(a,text=True).strip()


def main():
    archived=[]
    for directory in (P6,P7):
        x=subprocess.run(["sha256sum","--check","--quiet","FILES_SHA256SUMS"],
                         cwd=directory,capture_output=True,text=True)
        file=directory/"FILES_SHA256SUMS"
        archived.append({"path":str(file),"sha256":filehash(file),"entries":len(file.read_text().splitlines()),
                         "exit":x.returncode,"stderr":x.stderr})
    assert all(g["exit"]==0 for g in archived)
    files=[
       P7/"root_cause/summary.json",P7/"root_cause/saddle_and_cutoff_audit.json",P7/"root_cause/safeguard_controls.json",
       P7/"calibration/cohort_manifest.json",P7/"calibration/threshold_lock.json",
       P7/"calibration/calibration_contexts.jsonl.gz",P7/"calibration/validation_contexts.jsonl.gz",
       P7/"paired_48/paired_48_contexts.jsonl.gz",P7/"independent_hard_cases/independent_hard_contexts.jsonl.gz",
       P6/"profiling/input_manifest.json",P6/"profiling/baseline_raw.jsonl",P6/"profiling/solver_inputs.jsonl.gz",
       P6/"src/geometry.py",P6/"src/profile_stage2.py",P7/"sgal/src/p7_common.py",P7/"sgal/src/root_cause.py",
       P7/"sgal/src/optimizer.py",P0/"amfr/profiling/cohort.jsonl",P0/"amfr/profiling/full_stage12.jsonl",
       UPSTREAM/"src/slices/core.py",UPSTREAM/"src/slices/gfnff_helper.py",
       UPSTREAM/"src/slices/_vendor/gfnff/libgfnff.so.0.1.1",
       UPSTREAM/"src/slices/_vendor/gfnff_extra/param_gfnff_legacy86.xtb"
    ]
    git=["git","-C",str(UPSTREAM)]
    source={"path":str(UPSTREAM),"tag":cmd(*git,"describe","--tags","--exact-match"),
      "commit":cmd(*git,"rev-parse","HEAD"),"status":cmd(*git,"status","--short"),
      "history":archived,"inputs":[{"path":str(f),"bytes":f.stat().st_size,"sha256":filehash(f)} for f in files]}
    assert source["status"]==""
    write_json(P8/"audit/source_manifest.json",source)
    write_json(P8/"audit/environment.json",{
      "precheck":{"hostname":"compute-1","logical_cores":180,"load_1_5_15":[34.99,34.40,34.84],
                  "memory_available_TiB":1.4,"disk_available_TiB":966,"local_time":"2026-11-21 15:13:07 Asia/Shanghai"},
      "postcheck":{"hostname":platform.node(),"local_time":cmd("date","-Iseconds"),"load":cmd("uptime"),
                   "disk_available_bytes":shutil.disk_usage(P8).free,"python_executable":sys.executable,"python":sys.version,
                   "versions":{k:md.version(k) for k in ("numpy","pymatgen","scipy","torch","ase")}},
      "cpu_scope":{"CUDA_VISIBLE_DEVICES":"","stage3":False,"generation":False,"training":False,"DFT":False,
                   "GPU_api_calls":False,"blas_threads":1,"workers_per_batch":4}})
if __name__=="__main__":
    main()

