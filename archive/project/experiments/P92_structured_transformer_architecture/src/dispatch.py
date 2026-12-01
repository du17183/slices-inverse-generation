"""Account for card-hold seconds across both routes and coordinate fixed panels."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from pathlib import Path
import os
import signal
import socket
import subprocess
import sys
import time

from run_panel import TOP, TRACK, SEEDS, CARDS, dump, read, sha

LEDGER = TOP.parent / "P89_fixedcoverage_multiseed_validation/logs"
BUDGET = 28800


@contextmanager
def lock():
    with (LEDGER / "shared_gpu_budget.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        log = LEDGER / "shared_gpu_budget.json"
        rows = read(log) if log.exists() else []
        yield rows
        dump(log, rows)


def spawn(seed, action, target, env=None, card=None):
    key = f"{seed}_{action}_{target}" + (f"_gpu{card}" if card is not None else "")
    exe = os.environ["ALIGNN_PY"] if action == "alignn" else sys.executable
    with (TOP / "logs" / (key + ".log")).open("a") as log:
        return subprocess.Popen([exe, "-u", str(TOP / "src/run_panel.py"), str(seed), action, target],
                                env=env, cwd=TOP, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def kill(p):
    if p is not None and p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def gpu(seed, action, target, card, cap):
    uid = CARDS[str(card)]
    cap = int(cap)
    assert socket.gethostname() == "compute-2"
    query = ["nvidia-smi", "-i", str(card)]
    options = ["--format=csv,noheader,nounits"]
    gpu_data = subprocess.check_output(query + ["--query-gpu=uuid,name,memory.free,compute_mode"] + options, text=True, timeout=8).strip()
    fields = [x.strip() for x in gpu_data.split(",")]
    assert fields[0] == uid and "H20" in fields[1] and int(fields[2]) >= 18432 and fields[3] == "Default", gpu_data
    apps = subprocess.check_output(query + ["--query-compute-apps=gpu_uuid,pid,used_memory"] + options, text=True, timeout=8).strip()
    with lock() as entries:
        assert not any(row["status"] is None and row["card"] == card for row in entries)
        seconds = sum(row["reserved_s"] if row["status"] is None else row["wall_s"] for row in entries)
        if seconds+cap > BUDGET:
            raise TimeoutError(f"Shared GPU budget at {seconds} held/reserved seconds")
        idx = len(entries)
        start = time.time()
        entries.append(dict(track=TRACK, seed=seed, action=action, panel_or_arm=target, card=card, uuid=uid,
                            device=gpu_data, processes_before=apps, wall_start=start, reserved_s=cap, status=None))
    job, rc = None, 1
    try:
        env = os.environ | dict(CUDA_VISIBLE_DEVICES=uid, P86_CARD=str(card), P88_LEASE_START_EPOCH=str(start),
                               P76X_DEADLINE_EPOCH=str(start+cap-8))
        job = spawn(seed, action, target, env, card)
        rc = job.wait(timeout=cap-5)
    except subprocess.TimeoutExpired:
        rc = 124
        kill(job)
    finally:
        kill(job)
        end = time.time()
        processes_after = subprocess.check_output(query + ["--query-compute-apps=gpu_uuid,pid,used_memory"] + options,
                                                  text=True, timeout=8).strip()
        with lock() as entries:
            entries[idx].update(status=rc, wall_end=end, wall_s=end-start, pid=job.pid if job else None, processes_after=processes_after)
    if rc:
        raise RuntimeError((TRACK, seed, action, target, card, rc))
    print(TRACK, seed, action, target, card, round(end-start, 2), flush=True)


def run_cpu(seed, action, target):
    job = spawn(seed, action, target)
    if job.wait():
        raise RuntimeError((seed, action, target, job.returncode))


def training():
    seeds = SEEDS[TRACK]
    configs = {seed: read(TOP / f"runs/{seed}/configs/protocol.json") for seed in seeds}
    plan = {}
    if TRACK == "P89":
        with ThreadPoolExecutor(max_workers=2) as pool:
            def ada_lane():
                for seed in seeds:
                    gpu(seed, "train", "AdaMTP", 6, 550)
                    plan[seed] = pool.submit(run_cpu, seed, "plans", "-")
            def baseline_lane():
                for seed in seeds:
                    gpu(seed, "train", "MLE", 0, 550)
                    gpu(seed, "train", "K2", 0, 550)
            ada = pool.submit(ada_lane)
            base = pool.submit(baseline_lane)
            ada.result()
            base.result()
            for seed in seeds:
                plan[seed].result()
            def variant_lane(card, target):
                for seed in seeds:
                    gpu(seed, "train", target, card, 550)
            left = pool.submit(variant_lane, 0, "TypeMatchedRandom")
            right = pool.submit(variant_lane, 6, "FixedCoverage")
            left.result()
            right.result()
    else:
        s = seeds[0]
        cfg = configs[s]
        with ThreadPoolExecutor(max_workers=2) as pool:
            def lane(card):
                for arm in cfg["arms"]:
                    if cfg["train_cards"][arm] == card:
                        gpu(s, "train", arm, card, 850)
            list(pool.map(lane, (0, 6)))
    dump(TOP / "runtime/training_complete.json", dict(seeds=seeds, completion=time.time()))


def panels(phases):
    # One CUDA panel lane per card at a time, with CPU consumers across at most two seed panels.
    seeds = SEEDS[TRACK]
    for phase in phases:
        with ThreadPoolExecutor(max_workers=2) as cpu_pool:
            pending = []
            for seed in seeds:
                run_cpu(seed, "panel", phase)
                env = os.environ | {"P_RECON_CPUS": "38" if TRACK == "P89" else "56"}
                consumers = [spawn(seed, "reconstruction", phase, env), spawn(seed, "alignn", phase, env)]
                def cpu_finish(s, jobs, stage):
                    for p in jobs:
                        if p.wait():
                            raise RuntimeError((s, stage, p.returncode))
                    run_cpu(s, "statistics", stage)
                try:
                    with ThreadPoolExecutor(max_workers=2) as cards:
                        cap = {"dev": 1700, "test": 1150, "c0": 400}[phase]
                        list(cards.map(lambda card: gpu(seed, "generate", phase, card, cap), (0, 6)))
                except BaseException:
                    for p in consumers:
                        kill(p)
                    raise
                pending.append(cpu_pool.submit(cpu_finish, seed, consumers, phase))
                if len(pending) >= 2:
                    pending.pop(0).result()
            for worker in pending:
                worker.result()
        dump(TOP / f"runtime/{phase}_complete.json", dict(seeds=seeds, completion=time.time()))


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    mode = sys.argv[1]
    with (TOP / "runtime/dispatch.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if TRACK == "P92" and mode in ("all", "probe"):
            gpu(SEEDS[TRACK][0], "probe", "causal395", 6, 440)
        if mode in ("all", "training"):
            training()
        if mode in ("all", "panels"):
            panels(tuple(sys.argv[2:]) or ("dev", "test", "c0"))


if __name__ == "__main__":
    main()
