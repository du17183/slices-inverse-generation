"""Record CPU resource and immutable P6/native source identities."""
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from p7_common import ROOT,P6,P0,UPSTREAM,filehash,write_json


def cmd(*x):
    return subprocess.check_output(x,text=True).strip()


def main():
    p6_files=("FILES_SHA256SUMS","README.md","reports/P6_Profiling_Report.md","reports/P6_Gradient_Report.md",
              "reports/P6_Optimization_Report.md","reports/P6_GO_STOP_Decision.md","src/geometry.py",
              "src/profile_stage2.py","src/paired_optimize.py","src/periodic_distance.py",
              "profiling/solver_inputs.jsonl.gz","profiling/input_manifest.json","profiling/baseline_raw.jsonl",
              "optimization/optimize_raw.jsonl","optimization/objective_outlier_diagnostic.json",
              "gradients/gradient_validation.csv")
    raw=[
      ROOT/"sgal/configs/cpu_env.sh",
      Path("@ATTACHMENTS@/876a91e1-10c2-4887-beed-2f9645eb4df9/已粘贴的文本.txt"),
      *[P6/name for name in p6_files],
      P0/"amfr/profiling/cohort.jsonl",P0/"amfr/profiling/full_stage12.jsonl",
      *[UPSTREAM/"src/slices"/name for name in
       ("core.py","relax_backends.py","tobascco_net.py","gfnff_helper.py","_vendor/gfnff/libgfnff.so.0.1.1",
        "_vendor/gfnff_extra/param_gfnff_legacy86.xtb")],
    ]
    check=subprocess.run(["sha256sum","--check","--quiet","FILES_SHA256SUMS"],cwd=P6,
                         capture_output=True,text=True)
    assert check.returncode==0
    write_json(ROOT/"audit/source_manifest.json",{
       "upstream":str(UPSTREAM), "tag":cmd("git","-C",str(UPSTREAM),"describe","--tags","--exact-match"),
       "commit":cmd("git","-C",str(UPSTREAM),"rev-parse","HEAD"),
       "status":cmd("git","-C",str(UPSTREAM),"status","--short"),
       "p6_freeze_entries":len((P6/"FILES_SHA256SUMS").read_text().splitlines()),
       "p6_postcheck_exit_code":check.returncode,
       "sources":[{"path":str(f),"size":f.stat().st_size,"sha256":filehash(f)} for f in raw]})
    usage=shutil.disk_usage(ROOT)
    write_json(ROOT/"audit/environment.json",{
       "precheck":{"date_local":"2026-11-21T14:44:05+08:00","hostname":"compute-1","logical_cpus":180,
                   "load_1_5_15min":[35.61,34.45,34.53],"memory_available_tib":1.4,"filesystem_available_tib":967},
       "post": {"date":cmd("date","-Iseconds"),"hostname":platform.node(),"uptime":cmd("uptime"),
                "files_free_bytes":usage.free,"python":sys.version,"python_exe":sys.executable,
                "versions":{k:importlib.metadata.version(k) for k in ("scipy","numpy","pymatgen","ase")}},
       "scope":{"cuda_visible_devices":"","gpu_access":False,"stage3_mlip":False,"dft":False,
                "model_training":False,"generation":False,"blas_threads_per_process":1,
                "cpu_workers_per_batch":4}})
if __name__=="__main__":
    main()

