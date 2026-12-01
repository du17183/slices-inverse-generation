"""P47 GPU3 sampling sidecar. Only publish a verified complete C0/C2 arm."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import resources47
from gpu44 import snapshot
from study47 import DATA, HERE, PLAN, data, dump, root, sha, weight_path

DPLAN = HERE / "config/dual_gpu_plan.json"
STAGING = HERE / "runtime/gpu3_sampling"


def guard(empty=False):
    plan = data(DPLAN)
    if time.time() >= float(os.environ["P47_GPU_STOP_EPOCH"]):
        raise TimeoutError("P47 GPU3 holds no more than 1200 s")
    if os.environ["CUDA_VISIBLE_DEVICES"] != plan["gpu3_uuid"]:
        raise RuntimeError("GPU3 UUID mismatch")
    state = snapshot()
    card = next(row for row in state["cards"] if row["uuid"] == plan["gpu3_uuid"])
    pids = [p for p in state["processes"] if p["uuid"] == card["uuid"] and (empty or p["pid"] != os.getpid())]
    if (card["name"] != "NVIDIA H20" or card["index"] != plan["gpu3_index"] or pids
            or (empty and (card["used_mib"] > 1 or card["util_pct"] != 0))):
        raise RuntimeError(f"GPU3 resource conflict {card} {pids}")
    return card


def worker(arm):
    resources47.guard = guard
    import sample47
    sample47.root = lambda name: STAGING / name
    if arm == "parity":
        folder = STAGING / "engineering_smoke"
        folder.mkdir(parents=True)
        source = root(folder.name)
        (folder / "step_24").symlink_to(source / "step_24", target_is_directory=True)
        sample47.main("A6", smoke=True)
        checked = {}
        for d in ("C0", "C2"):
            a = data(source / "sampling" / d / "raw.json")
            b = data(folder / "sampling" / d / "raw.json")
            if len(a) != PLAN["smoke_requests"] or len(b) != len(a):
                raise RuntimeError("Cross-device engineering result is incomplete")
            checked[d] = sum(x["token_ids"] == y["token_ids"] for x, y in zip(a, b, strict=True))
            if checked[d] != len(a):
                raise RuntimeError(f"GPU0/GPU3 engineering parity failed {checked}")
        dump(DATA / "gpu3_sampling_parity.json", dict(status="PASS", identical_requests=checked,
             observable="entire 415-token tape", gen_controls="first EOS and H1/cache engineering smoke kept separate"))
    else:
        if arm not in data(DPLAN)["gpu3_arms"]:
            raise RuntimeError(arm)
        sample47.main(arm)


def publish(arm):
    expect = weight_path(arm)
    stage = STAGING / arm
    destination = root(arm)
    info = {}
    for d in ("C0", "C2"):
        out = stage / d
        timing = data(out / "decode_timing.json")
        raw = out / "raw.json"
        assert timing["requests"] == PLAN["gen_count"] and timing["weight_sha"] == expect[1]
        assert timing["model_step"] == expect[2] and not timing["future_heads_called"]
        assert len(data(raw)) == PLAN["gen_count"]
        assert not (destination / d).exists()
        info[d] = dict(raw_sha=sha(raw),timing_sha=sha(out / "decode_timing.json"),requests=timing["requests"])
    destination.mkdir(exist_ok=True)
    for d in ("C0", "C2"):
        (stage / d).rename(destination / d)
    dump(DATA / f"gpu3_admitted_{arm}.json", dict(arm=arm,weight_sha=expect[1],decode=info))


def driver():
    assert socket.gethostname() == "compute-1"
    subprocess.run(["sha256sum", "--quiet", "-c", "config/dual_gpu_ops.sha256"], cwd=HERE, check=True)
    subprocess.run(["sha256sum", "--quiet", "-c", "config/execution.sha256"], cwd=HERE, check=True)
    plan = data(DPLAN)
    assert plan["gpu0_max_s"] + plan["gpu3_max_s"] <= PLAN["gpu_cap_s"]
    assert data(DATA / "gpu_start.json")["card"]["index"] == 0
    assert data(DATA / "pilot_budget.json")["status"] == "PASS"
    os.environ["CUDA_VISIBLE_DEVICES"] = plan["gpu3_uuid"]
    start = time.time()
    end = start + plan["gpu3_max_s"]
    os.environ["P47_GPU_STOP_EPOCH"] = str(end)
    passed = False
    status = "STOP"
    done = []
    try:
        card = guard(empty=True)
        dump(DATA / "gpu3_route.json", dict(card=card,host=plan["host"],start_s=start,deadline_s=end,arms=plan["gpu3_arms"]))
        available = ["parity", *plan["gpu3_arms"]]
        for arm in available:
            left = end - time.time()
            if left <= 0:
                raise TimeoutError("GPU3 logical and residency limits")
            log = HERE / "logs" / f"gpu3_sample_{arm}.log"
            with log.open("x") as f:
                subprocess.run(["timeout", "--signal=TERM", "--kill-after=4", str(left),
                     sys.executable, "-u", __file__, "--worker", arm], env=os.environ.copy(),
                     cwd=HERE, stdout=f, stderr=subprocess.STDOUT, check=True)
            if arm != "parity":
                publish(arm)
                done.append(arm)
            else:
                passed = True
            print("GPU3 complete",arm,flush=True)
        status = "PASS"
    except BaseException as exc:
        dump(DATA / "gpu3_error.json", dict(reason=repr(exc),admitted=done))
        raise
    finally:
        snap = snapshot()
        exit_pids = [x for x in snap["processes"] if x["uuid"] == plan["gpu3_uuid"]]
        dump(DATA / "gpu3_receipt.json", dict(status=status, host=plan["host"],selected_uuid=plan["gpu3_uuid"],
             elapsed_s=time.time()-start,parity_passed=passed,admitted=done,target_processes_at_exit=exit_pids,
             snapshot=snap))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2])
    else:
        driver()
