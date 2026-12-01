"""compute-2 handoff for the three unfinished P47 cells."""
import csv
import io
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import resources47
from study47 import DATA, HERE, PLAN, data, dump, root, sha, weight_path


RUN = HERE / "runtime/compute-2_gpu0_resume_001"
APPROVAL = DATA / "compute-2_gpu0_resume_authorization.json"
RECEIPT = DATA / "compute-2_gpu0_resume_receipt.json"
HOST = "compute-2"
UUID = "GPU-REDACTED"
OFFSET = 140


def query(selector, fields):
    raw = subprocess.check_output(["nvidia-smi", "-i", "0", f"--query-{selector}={fields}",
                                   "--format=csv,noheader,nounits"], text=True, timeout=5)
    return [[value.strip() for value in row] for row in csv.reader(io.StringIO(raw)) if row]


def snapshot():
    ((index, uuid, name, used, free, util),) = query("gpu", "index,uuid,name,memory.used,memory.free,utilization.gpu")
    processes = [dict(uuid=u, pid=int(p), used_mib=int(m)) for u, p, m in
                 query("compute-apps", "gpu_uuid,pid,used_gpu_memory")]
    return dict(timestamp=time.time(), index=int(index), uuid=uuid, name=name, used_mib=int(used),
                free_mib=int(free), util_pct=int(util), processes=processes)


def start_ticks(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return int(fields[19])


def unknown_processes(state, approval, own_pid=None):
    return [p for p in state["processes"]
            if p["pid"] != own_pid
            and approval["approved_peers"].get(str(p["pid"]), -1) != start_ticks(p["pid"])]


def guard(empty=False):
    approval = data(APPROVAL)
    assert socket.gethostname() == approval["host"] == HOST
    assert os.environ["CUDA_VISIBLE_DEVICES"] == approval["uuid"] == UUID
    if time.monotonic() >= float(os.environ["P47_RESUME_DEADLINE"]):
        raise TimeoutError("P47 compute-2 allocation expired")
    state = snapshot()
    other = unknown_processes(state, approval, None if empty else os.getpid())
    if (state["index"], state["uuid"], state["name"]) != (0, UUID, "NVIDIA H20") or other:
        raise RuntimeError(f"GPU identity or resource conflict: {state}")
    if state["free_mib"] < 12288 or (empty and not state["processes"] and state["used_mib"] > 1):
        raise RuntimeError(f"Preflight GPU memory conflict: {state}")
    return state


def worker(task):
    resources47.guard = guard
    import sample47

    roster = data(DATA / "roster.json")
    sample47.root = lambda arm: RUN / task / arm
    if task == "A4":
        sample47.main("A4")
        return
    assert task in ("parity", "remaining")
    smoke = task == "parity"

    def inputs(path):
        if path == DATA / "roster.json":
            return roster[:PLAN["gen_batch"]] if smoke else roster[OFFSET:]
        if path == DATA / "operation_order.json":
            return [dict(arm="A6", decodes=["C0", "C2"] if smoke else ["C2"])]
        return data(path)

    sample47.data = inputs
    sample47.main("A6")


def validate_rows(rows, roster, arm):
    identity = weight_path(arm)[1]
    for row, ref in zip(rows, roster, strict=True):
        assert all(row[k] == ref[k] for k in ("request_id", "candidate_id", "condition", "batch_id", "target_system"))
        assert row["rng_seed"] == ref["rng"] and row["weight_sha"] == identity
        assert len(row["token_ids"]) == 415


def parity():
    roster = data(DATA / "roster.json")[:PLAN["gen_batch"]]
    checked = {}
    for dec in ("C0", "C2"):
        old = root("A6") / dec / "batch_000.json"
        new = RUN / "parity" / "A6" / dec / "raw.json"
        l, r = data(old), data(new)
        validate_rows(l, roster, "A6")
        validate_rows(r, roster, "A6")
        differing = [x["request_id"] for x, y in zip(l, r, strict=True) if x["token_ids"] != y["token_ids"]]
        checked[dec] = dict(n=len(l), mismatched=differing, reference_sha=sha(old), replay_sha=sha(new))
    passed = not any(record["mismatched"] for record in checked.values())
    dump(RUN / "token_parity.json", dict(status="PASS" if passed else "FAIL", weight_sha=weight_path("A6")[1],
                                          reference_host="compute-1", replay_host=HOST, **checked))
    assert passed, "Cross-host parity mismatch"


def publish():
    roster = data(DATA / "roster.json")
    completed, resumed = root("A6") / "C2", RUN / "remaining" / "A6" / "C2"
    old_batches = sorted(completed.glob("batch_*.json"))
    new_batches = sorted(resumed.glob("batch_*.json"))
    old_rows = [row for batch in old_batches for row in data(batch)]
    new_rows = [row for batch in new_batches for row in data(batch)]
    assert len(old_rows) == OFFSET and data(resumed / "raw.json") == new_rows
    validate_rows(old_rows + new_rows, roster, "A6")
    timing = data(resumed / "decode_timing.json")
    assert timing["weight_sha"] == weight_path("A6")[1] and timing["requests"] == len(new_rows)
    assert not (completed / "raw.json").exists() and not (completed / "decode_timing.json").exists()
    preserved = {batch.name: sha(batch) for batch in old_batches}
    interval = old_batches[-1].stat().st_mtime - (root("A6") / "C0" / "decode_timing.json").stat().st_mtime
    assert interval > 0
    a4 = RUN / "A4" / "A4"
    for dec in ("C0", "C2"):
        validate_rows(data(a4 / dec / "raw.json"), roster, "A4")
        clock = data(a4 / dec / "decode_timing.json")
        assert clock["weight_sha"] == weight_path("A4")[1] and clock["requests"] == len(roster)
        assert not (root("A4") / dec).exists()
    for batch in new_batches:
        chunk = data(batch)
        target = completed / f"batch_{chunk[0]['candidate_id']:03d}.json"
        assert not target.exists()
        dump(target, chunk)
    assert all(sha(completed / name) == digest for name, digest in preserved.items())
    dump(completed / "raw.json", old_rows + new_rows)
    timing.update(requests=len(roster), seconds=timing["seconds"] + interval,
                  raw_readout_ok=sum(row["readout_status"] == "OK" for row in old_rows + new_rows),
                  prior_gpu0_timing_from_completion_mtimes_s=interval,
                  recovered_requests={"compute-1 GPU0": len(old_rows), "compute-2 GPU0": len(new_rows)})
    dump(completed / "decode_timing.json", timing)
    for dec in ("C0", "C2"):
        (a4 / dec).rename(root("A4") / dec)
    dump(RUN / "endpoint_identity.json", dict(preserved_compute-1_batch_hashes=preserved,
         a6_c2_raw_sha=sha(completed / "raw.json"), a6_c2_prior_mtime_estimate_s=interval,
         a4_raw_sha={dec: sha(root("A4") / dec / "raw.json") for dec in ("C0", "C2")}))


def driver():
    for manifest in ("prereg", "execution", "compute-2_resume_ops"):
        subprocess.run(["sha256sum", "--quiet", "-c", f"config/{manifest}.sha256"], cwd=HERE, check=True)
    approval = data(APPROVAL)
    assert approval["scope"] == "P47 cross-host recovery: parity, A6 C2 suffix, A4 C0/C2"
    assert not RECEIPT.exists() and not (DATA / "gpu_receipt.json").exists()
    first = data(HERE / "logs/gpu0_resource_stop_after_a6_partial/gpu_receipt.json")
    second = data(DATA / "gpu3_receipt.json")
    already = first["elapsed_s"] + second["elapsed_s"]
    reserved = data(HERE / "config/dual_gpu_plan.json")["gpu3_max_s"] - second["elapsed_s"]
    assert 0 < approval["budget_s"] <= min(reserved, PLAN["gpu_cap_s"] - already)
    RUN.mkdir()
    os.environ["CUDA_VISIBLE_DEVICES"] = UUID
    started = time.monotonic()
    deadline = started + approval["budget_s"]
    os.environ["P47_RESUME_DEADLINE"] = str(deadline)
    tasks = []
    initial = None
    try:
        initial = guard(empty=True)
        for task in ("parity", "remaining", "A4"):
            guard(empty=True)
            left = deadline - time.monotonic() - 8  # allow process exit and NVML final query
            if left <= 0:
                raise TimeoutError("Insufficient remaining compute-2 GPU budget")
            with (RUN / f"{task}.log").open("x") as log:
                subprocess.run(["timeout", "--signal=TERM", "--kill-after=3", str(left), sys.executable,
                                "-u", __file__, "--worker", task], check=True, stdout=log, stderr=subprocess.STDOUT)
            if task == "parity":
                parity()
            tasks.append(task)
            print(f"compute-2 GPU0 {task} complete", flush=True)
    except Exception as exc:
        dump(RUN / "stop.json", dict(error=repr(exc), completed=tasks))
        raise
    finally:
        final = snapshot()
        held = time.monotonic() - started if initial is not None else 0
        others = unknown_processes(final, approval)
        passed = len(tasks) == 3 and not others and held <= approval["budget_s"]
        dump(RECEIPT, dict(status="PASS" if passed else "STOP", host=HOST, card_index=0, uuid=UUID,
                             elapsed_s=held, initial=initial, final=final, unexpected_at_exit=others,
                             completed=tasks, authority_sha=sha(APPROVAL)))
    if not passed:
        raise RuntimeError("compute-2 GPU resource or deadline at exit")
    publish()
    dump(DATA / "gpu_receipt.json", dict(status="PASS", host="compute-1 + compute-2", card=first["card"],
         elapsed_s=already + held, gpu0_elapsed_s=first["elapsed_s"], gpu3_parallel_elapsed_s=second["elapsed_s"],
         compute-2_gpu0_recovery_elapsed_s=held, remaining_target_pids=[],
         coverage=dict(main_requests=7000, matched_cost=1000, engineering_requests=168), final=final,
         complete_phase_files=["logs/gpu0_resource_stop_after_a6_partial/gpu_receipt.json",
                               "data/gpu3_receipt.json", str(RECEIPT.relative_to(HERE))]))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        driver()
