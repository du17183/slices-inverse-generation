"""Operational adapter for the exact GPU and peer approved for P47."""
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import gpu47
import resources47
from study47 import DATA, HERE, data, dump, sha

APPROVAL = DATA / "gpu0_share_authorization_20261124.json"
PROGRAMS = {"train47.py", "sample47.py", "diagnose47.py"}


def identity():
    approved = data(APPROVAL)
    if socket.gethostname() != approved["host"]:
        raise RuntimeError("P47 sharing approval is tied to compute-1")
    return approved


def start_ticks(pid):
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    except FileNotFoundError:
        return None


def peers_for(snapshot, approved, own_pid=None):
    selected = [row for row in snapshot["processes"] if row["uuid"] == approved["uuid"]]
    peer = []
    unexpected = []
    for row in selected:
        pid = row["pid"]
        if pid == own_pid:
            continue
        if (pid == approved["approved_peer_pid"]
                and approved["peer_start_ticks"] is not None
                and start_ticks(pid) == approved["peer_start_ticks"]):
            peer.append(row)
        else:
            unexpected.append(row)
    return peer, unexpected


def target(snapshot, approved):
    row = next(row for row in snapshot["cards"] if row["uuid"] == approved["uuid"])
    if row["index"] != approved["index"] or row["name"] != "NVIDIA H20":
        raise RuntimeError(f"GPU0 identity mismatch {row}")
    return row


def select_gpu0():
    current = gpu47.snapshot()
    approved = identity()
    row = target(current, approved)
    peers, unexpected = peers_for(current, approved)
    if unexpected or (not peers and row["used_mib"] > 1):
        print("GPU0 resource conflict", row, unexpected, flush=True)
        return current, []
    free = int(subprocess.check_output(["nvidia-smi", "-i", str(row["index"]),
          "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True, timeout=5).strip())
    if free < 12288:
        print(f"GPU0 memory headroom below 12 GiB ({free} MiB)", flush=True)
        return current, []
    return current, [row]


def charge_two_cards():
    config=HERE/"config/dual_gpu_plan.json"
    if config.is_file():
        begin=data(DATA/"gpu_start.json")["start_s"]
        bounded=begin+data(config)["gpu0_max_s"]
        if time.time() >= bounded:
            raise TimeoutError("GPU0 second-device budget partition")
        os.environ["P47_GPU_STOP_EPOCH"]=str(min(float(os.environ["P47_GPU_STOP_EPOCH"]),bounded))


def adopt_gpu3(arm):
    route=DATA/"gpu3_route.json"
    if not route.is_file():
        return False
    rt=data(route)
    if arm not in rt["arms"]:
        return False
    admitted=DATA/f"gpu3_admitted_{arm}.json"
    terminal=DATA/"gpu3_receipt.json"
    while not admitted.is_file():
        if terminal.exists():
            return False
        shared_guard(empty=True)
        time.sleep(1)
    record=data(admitted)
    for dec, expected in record["decode"].items():
        path=HERE/"runs"/arm/dec
        if sha(path/"raw.json")!=expected["raw_sha"] or sha(path/"decode_timing.json")!=expected["timing_sha"]:
            raise RuntimeError(f"GPU3 source hash mismatch {arm}/{dec}")
    print("Validated GPU3 production artifact",admitted,flush=True)
    return True


def shared_guard(empty=False):
    approved = identity()
    if time.time() >= float(os.environ["P47_GPU_STOP_EPOCH"]):
        raise TimeoutError("P47 cumulative 3 GPU·h limit")
    if os.environ["CUDA_VISIBLE_DEVICES"] != approved["uuid"]:
        raise RuntimeError("P47 worker is not restricted to the approved GPU UUID")
    current = gpu47.snapshot()
    row = target(current, approved)
    peers, unexpected = peers_for(current, approved, None if empty else os.getpid())
    if unexpected or (empty and not peers and row["used_mib"] > 1):
        raise RuntimeError(f"Unapproved GPU0 resource change {row} {unexpected}")
    return row


def launch_child(argv, **kwargs):
    if argv[0] == "timeout":
        entry = Path(argv[6])
        if entry.parent != HERE / "src" or entry.name not in PROGRAMS:
            raise RuntimeError(f"Unexpected P47 child entry {entry}")
        argv = [*argv[:6], str(Path(__file__).resolve()), "--worker", entry.name, *argv[7:]]
    return subprocess.run(argv, **kwargs)


def main():
    if sys.argv[1:2] == ["--worker"]:
        name = sys.argv[2]
        if name not in PROGRAMS:
            raise ValueError(name)
        entry = HERE / "src" / name
        resources47.guard = shared_guard
        charge_two_cards()
        if name == "sample47.py" and len(sys.argv) == 4 and adopt_gpu3(sys.argv[3]):
            return
        sys.argv = [str(entry), *sys.argv[3:]]
        runpy.run_path(str(entry), run_name="__main__")
        return

    approved = identity()
    gpu47.free = select_gpu0
    gpu47.subprocess = SimpleNamespace(run=launch_child, STDOUT=subprocess.STDOUT)
    try:
        gpu47.main()
    finally:
        if (DATA / "gpu_receipt.json").is_file():
            receipt = data(DATA / "gpu_receipt.json")
            peers, unexpected = peers_for(receipt["final"], approved)
            dump(DATA / "gpu0_sharing_receipt.json", dict(
                approved_peer_at_exit=peers, all_other_gpu0_processes_at_exit=unexpected,
                p47_context_released=not unexpected, held_s=receipt["elapsed_s"],
                controller_status=receipt["status"]))


if __name__ == "__main__":
    main()
