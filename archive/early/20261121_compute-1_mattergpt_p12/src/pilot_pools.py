"""QE launch at the same physics and a different explicit pool layout."""
import json
import os
import signal
import subprocess
import time

import numpy as np
import psutil

from pilot import ROOT, STAGES, digest, make_input, parse, write_json


def run_job(formula, name, s, mode, grid, cutoffs, spin, cores, parent=None, points=None, timeout=900, pools=8):
    directory = ROOT / "calculations" / STAGES[mode] / f"{formula}_{name}"
    directory.mkdir(exist_ok=False)
    scratch = directory / "scratch"
    scratch.mkdir()
    if parent:
        import shutil
        src = parent / "scratch/pilot.save"
        dest = scratch / "pilot.save"
        dest.mkdir()
        for filename in ("data-file-schema.xml", "charge-density.dat", "charge-density.hdf5", "paw.txt"):
            if (src / filename).is_file():
                shutil.copy2(src / filename, dest / filename)
        if not any(dest.glob("charge-density.*")):
            raise RuntimeError("Missing final SCF charge density")
        for p in src.glob("*.UPF"):
            shutil.copy2(p, dest / p.name)
    wd = directory / "input.in"
    wd.write_text(make_input(s, mode, grid, cutoffs, spin, directory, points))
    s.to(filename=str(directory / "input.cif"))
    write_json(directory / "input.json", s.as_dict())
    command = [
        "/usr/bin/time", "-o", str(directory / "gnu_time.txt"), "-f", "%U %S %M %e",
        "nice", "-n", "8", "taskset", "-c", ",".join(map(str, cores)),
        "mpirun", "-np", str(len(cores)), "--bind-to", "none",
        "pw.x", "-nk", str(pools), "-in", str(wd),
    ]
    metadata = {"id": directory.name, "formula": formula, "mode": mode, "grid": grid,
                "input_no_symmetry_nk": int(np.prod(grid)) if grid else len(points),
                "omp": 1, "k_pools": pools, "cpu_ids": cores, "mpi": len(cores), "spin": spin, "cutoff_wfc_Ry": cutoffs[0],
                "cutoff_rho_Ry": cutoffs[1], "command": command, "input_sha256": digest(wd.read_bytes()),
                "pseudopotentials": str(ROOT / "audit/pseudos.json"),
                "parent": parent.name if parent else None, "start_utc_epoch": time.time()}
    write_json(directory / "metadata.json", metadata)
    print(f"START {directory.name} {mode} {grid} {cutoffs} {spin} {len(cores)} ranks", flush=True)
    start = time.monotonic()
    rss_peak = 0
    cpu_samples = {}
    timed_out = False
    with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
        p = subprocess.Popen(command, cwd=directory, stdout=out, stderr=err, start_new_session=True)
        try:
            while p.poll() is None:
                if time.monotonic() - start > timeout:
                    timed_out = True
                    break
                try:
                    processes = psutil.Process(p.pid).children(recursive=True)
                    rss = 0
                    for proc in processes:
                        try:
                            rss += proc.memory_info().rss
                            if proc.name() == "pw.x":
                                cpu = proc.cpu_times()
                                cpu_samples[proc.pid, proc.create_time()] = cpu.user + cpu.system
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    rss_peak = max(rss_peak, rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                time.sleep(.2)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
    status = {**metadata, "returncode": p.returncode, "timed_out": timed_out,
              "wall_s": time.monotonic()-start, "peak_aggregate_rss_MiB_sampled": rss_peak/2**20}
    clock = directory / "gnu_time.txt"
    if clock.is_file():
        last = clock.read_text().splitlines()
        if last and len(last[-1].split()) == 4:
            try:
                u, sy, rss, measured = map(float, last[-1].split())
                status.update(user_s=u, system_s=sy, cpu_core_h=(u+sy)/3600,
                              gnu_single_peak_rss_MiB=rss/1024, gnu_wall_s=measured)
            except ValueError:
                pass
    if "cpu_core_h" not in status and cpu_samples:
        status["sampled_cpu_core_h_lower_bound"] = sum(cpu_samples.values())/3600
    try:
        status.update(parse(directory, mode))
        status["pass_execution"] = (
            p.returncode == 0 and status["job_done"] and status["electronic_fail_count"] == 0
            and (mode in ("nscf", "bands") or (status["scf_final_iterations"] and "total_energy_eV" in status))
        )
    except Exception as err:
        status.update(pass_execution=False, parse_error=repr(err))
    write_json(directory / "status.json", status)
    print(f"END {directory.name} pass={status['pass_execution']} {status['wall_s']:.2f}s "
          f"coreh={status.get('cpu_core_h')} F={status.get('max_force_eV_A')} "
          f"gap={status.get('indirect_gap_eV')} cls={status.get('classification')}", flush=True)
    return status, directory
