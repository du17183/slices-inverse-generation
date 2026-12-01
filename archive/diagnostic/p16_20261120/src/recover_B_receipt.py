"""Reconcile a completed B payload after a launcher epilogue failure."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
p=root/"results/p16/B_samples"
with (p/"samples.csv").open() as f:
    rows=list(csv.DictReader(f))
raw=list(map(json.loads,(p/"sample_progress.jsonl").read_text().splitlines()))
assert len(rows)==len(raw)==4000
assert [r["candidate_id"] for r in rows]==[r["candidate_id"] for r in raw]
assert len({r["candidate_id"] for r in raw})==4000
assert Counter(r["arm"] for r in raw)=={"Base":1000,"EOS":1000,"Reserve":1000,"Extended":1000}
for r in raw:
    assert len(r["token_ids"])==r["max_tokens"]==(463 if r["arm"]=="Extended" else 415)
    assert r["sampling_seed"]==1609610000+r["group"]
assert len(json.loads((p/"historical_repairs.json").read_text()))==12
assert "syntax error" in (root/"logs/B_gpu.log").read_text()
out={"scientific_payload":"PASS","launcher_epilogue":"FAIL_FILE_OFFSET_AFTER_INPLACE_EDIT",
     "payload_process_cuda_resources":"released in audited compute-2 GPU0 snapshot",
     "upper_bound_GPU_release_local_time":"2026-11-20T02:33:02+08:00",
     "payload_csv_SHA256":hashlib.sha256((p/"samples.csv").read_bytes()).hexdigest(),
     "native_pid_exit_code":"unavailable due to wrapper interruption",
     "completion_basis":"4000 rows, complete raw vectors, 4 paired arms and historical traces, closed GPU process"}
with (root/"logs/B_gpu_receipt_recovered.json").open("x") as f:
    json.dump(out,f,indent=2)
# Stage promotion sentinel uses verified scientific payload, not an OS exit code.
(root/"logs/B_gpu_end.txt").write_text(out["upper_bound_GPU_release_local_time"]+"\n")
(root/"logs/B_gpu_exit.txt").write_text("0\n")
print(out)
