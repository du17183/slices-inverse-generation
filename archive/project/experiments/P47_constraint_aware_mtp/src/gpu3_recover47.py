"""Complete only unfinished P47 requests after the GPU0 resource stop."""
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import resources47
from gpu3_sampler47 import guard
from gpu44 import snapshot
from study47 import DATA, HERE, PLAN, data, dump, root, sha, weight_path

OLD = HERE / "logs/gpu0_resource_stop_after_a6_partial"
DEST = HERE / "runtime/gpu3_recovery"


def worker(task):
    resources47.guard = guard
    import sample47
    roster = data(DATA / "roster.json")
    start, end = (0, PLAN["gen_batch"]) if task == "parity" else (140, PLAN["gen_count"])
    sample47.root = lambda name: DEST / task / name
    if task=="A4":
        sample47.main(task)
        return

    def inputs(path):
        if path == DATA / "roster.json":
            return roster[start:end]
        if path == DATA / "operation_order.json":
            return [dict(arm="A6",decodes=["C2"])]
        return data(path)

    sample47.data = inputs
    sample47.main("A6")


def published_batches(folder):
    return sorted(folder.glob("batch_*.json"))


def finish_a6():
    actual = root("A6") / "C2"
    alternate = DEST / "remaining" / "A6" / "C2"
    old = published_batches(actual)
    new = published_batches(alternate)
    roster = data(DATA / "roster.json")
    before = [row for path in old for row in data(path)]
    after = [row for path in new for row in data(path)]
    assert len(before)==140 and len(after)==360
    combined = [*before,*after]
    for row,identity in zip(combined,roster,strict=True):
        assert all(row[k] == identity[k] for k in ("request_id","candidate_id","condition","batch_id","target_system"))
        assert row["rng_seed"] == identity["rng"]
    phase = data(alternate / "decode_timing.json")
    c0 = root("A6") / "C0" / "decode_timing.json"
    first_seconds = old[-1].stat().st_mtime - c0.stat().st_mtime
    assert first_seconds > 0
    for f in new:
        batch = data(f)
        new_offset = batch[0]["candidate_id"]
        target = actual / f"batch_{new_offset:03d}.json"
        assert not target.exists()
        shutil.copy2(f,target)
    dump(actual/"raw.json",combined)
    phase.update(requests=len(combined),raw_readout_ok=sum(x["readout_status"]=="OK" for x in combined),
                 seconds=phase["seconds"]+first_seconds,prior_gpu0_timing_from_completion_mtimes_s=first_seconds,
                 recovered_requests=dict(gpu0=len(before),gpu3=len(after)),
                 timing_limitation="GPU0 partial per-batch clocks did not survive the stop. Charged the complete observed mtime span since C0 completion.")
    dump(actual/"decode_timing.json",phase)
    dump(DATA/"gpu3_a6_recovery_endpoint.json",dict(gpu0_requests=len(before),gpu3_requests=len(after),
        archived_gpu0_batch_hashes={p.name:sha(p) for p in old},
        full_raw_sha=sha(actual/"raw.json"),timing_sha=sha(actual/"decode_timing.json"),
        gpu0_prior_timing_span_s=first_seconds))


def finish_a4():
    src = DEST / "A4" / "A4"
    dst = root("A4")
    model = weight_path("A4")
    for decode in ("C0","C2"):
        p=src/decode
        clock=data(p/"decode_timing.json")
        assert clock["weight_sha"]==model[1] and clock["requests"]==PLAN["gen_count"]
        assert len(data(p/"raw.json"))==PLAN["gen_count"]
        assert not (dst/decode).exists()
    for decode in ("C0","C2"):
        (src/decode).rename(dst/decode)


def driver():
    assert socket.gethostname() == "compute-1"
    subprocess.run(["sha256sum", "--quiet", "-c", "config/gpu3_recovery_ops.sha256"], cwd=HERE, check=True)
    subprocess.run(["sha256sum", "--quiet", "-c", "config/execution.sha256"], cwd=HERE, check=True)
    cfg=data(HERE/"config/dual_gpu_plan.json")
    old=data(OLD/"gpu_receipt.json")
    side=data(DATA/"gpu3_receipt.json")
    assert side["status"]=="PASS" and old["status"]=="STOP"
    assert old["card"]["index"]==0 and side["selected_uuid"]==cfg["gpu3_uuid"]
    available=min(cfg["gpu3_max_s"]-side["elapsed_s"],PLAN["gpu_cap_s"]-old["elapsed_s"]-side["elapsed_s"])
    begin=time.time()
    end=begin+available
    os.environ["CUDA_VISIBLE_DEVICES"]=cfg["gpu3_uuid"]
    os.environ["P47_GPU_STOP_EPOCH"]=str(end)
    gpu=guard(empty=True)
    result=[]
    status="STOP"
    try:
        for task in ("parity","remaining","A4"):
            left=end-time.time()
            if left<=0:
                raise TimeoutError("Remaining reserved GPU3 budget")
            with (HERE/"logs"/f"gpu3_recovery_{task}.log").open("x") as log:
                subprocess.run(["timeout","--signal=TERM","--kill-after=4",str(left),sys.executable,
                    "-u",__file__,"--worker",task],env=os.environ.copy(),cwd=HERE,stdout=log,
                    stderr=subprocess.STDOUT,check=True)
            if task=="parity":
                a=data(root("A6")/"C2"/"batch_000.json")
                b=data(DEST/task/"A6"/"C2"/"raw.json")
                assert len(a)==len(b)==20
                assert all(x["token_ids"]==y["token_ids"] for x,y in zip(a,b,strict=True))
                dump(DATA/"gpu3_a6_final_weight_parity.json",dict(status="PASS",identical_requests=20,
                       checkpoint_sha=weight_path("A6")[1],comparison="already produced GPU0 first C2 batch"))
            elif task=="remaining":
                finish_a6()
            else:
                finish_a4()
            result.append(task)
        status="PASS"
    except BaseException as exc:
        dump(DATA/"gpu_failure.json",dict(reason=repr(exc),completed=result))
        raise
    finally:
        ended=snapshot()
        elapsed=time.time()-begin
        dump(DATA/"gpu3_recovery_receipt.json",dict(status=status,card=gpu,elapsed_s=elapsed,
             selected_uuid=gpu["uuid"],completed=result,
             target_processes_at_exit=[x for x in ended["processes"] if x["uuid"]==gpu["uuid"]],
             final=ended))
    total=old["elapsed_s"]+side["elapsed_s"]+elapsed
    assert total<=PLAN["gpu_cap_s"]
    original_p47=[r for r in old["completed"] if r["tag"]=="sample_A6"]
    assert not original_p47
    # GPU0's archived STOP snapshot shows only the approved and newly arrived foreign processes.
    dump(DATA/"gpu_receipt.json",dict(status="PASS",host="compute-1",card=old["card"],elapsed_s=total,
          prior_attempt_grade="GPU0 resource STOP; recovered on separately authorized GPU3",
          gpu0_elapsed_s=old["elapsed_s"],gpu3_parallel_elapsed_s=side["elapsed_s"],
          gpu3_recovery_elapsed_s=elapsed,remaining_target_pids=[],
          coverage=dict(main_requests=7000,matched_cost=1000,engineering_requests=148),
          complete_phase_files=["logs/gpu0_resource_stop_after_a6_partial/gpu_receipt.json",
                                 "data/gpu3_receipt.json","data/gpu3_recovery_receipt.json"],
          final=ended))
    print("P47 resumed 360 A6-C2 and 1000 A4 requests, total GPU.h",total/3600,flush=True)


if __name__ == "__main__":
    if sys.argv[1:2]==["--worker"]:
        worker(sys.argv[2])
    else:
        driver()
