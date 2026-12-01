"""Sample the official Stage 1/2 pipeline without entering MLIP relaxation."""
import argparse
from collections import Counter
import contextlib
import functools
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import time
import traceback

import numpy as np
import slices.core as core
from scipy.optimize._differentiable_functions import ScalarFunction

ROOT = Path(os.environ["P6_ROOT"])
ARCHIVE = Path(os.environ["P6_P0"]) / "amfr/profiling"
CONFIG = json.loads((ROOT / "configs/protocol.json").read_text())
ACTIVE = None
GRADS = None
DATA = None
DECODER = None
FIRST_COORD = None


def dump(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sampling_plan():
    rows = load_rows(ARCHIVE / "cohort.jsonl")
    history = {r["id"]: r for r in load_rows(ARCHIVE / "full_stage12.jsonl")}
    selection = set()
    for lo in (1, 6, 11, 16):
        bin_rows = [r for r in rows if lo <= r["n"] < lo + 5
                    and "lbfgs_nit" in history[r["id"]]["timings"]]
        bin_rows.sort(key=lambda r: (history[r["id"]]["timings"]["lbfgs_nit"],
                                      hashlib.sha256(("P6:"+r["id"]).encode()).hexdigest()))
        selection |= {bin_rows[k]["id"] for k in np.linspace(0, len(bin_rows)-1, 12).round().astype(int)}
    assert len(rows) == len(history) == 500 and len(selection) == 48
    manifest = []
    for r in rows:
        old = history[r["id"]]
        manifest.append({k:v for k,v in r.items() if k not in ("SLICES", "ref_cif")} |
                        {"sequence_sha256":hashlib.sha256(r["SLICES"].encode()).hexdigest(),
                         "seed": (CONFIG["seed"] + int(r["id"].split("-")[-1])) % (2**32),
                         "historical_nit":old["timings"].get("lbfgs_nit"),
                         "historical_status":old["status"], "prototype":r["id"] in selection})
    return rows, manifest


def exact_degrees():
    """Independently count incidences before the original sole truncation."""
    shifts = np.asarray(core.OFFSET, dtype=int)
    edges = np.asarray(DECODER.edge_indices, dtype=int)
    t = shifts[:, None, :] + DECODER.to_jimages
    inside = np.all((t >= -1) & (t <= 1), axis=-1)
    dest = ((t[..., None, :] == shifts).all(-1)).argmax(-1)
    n = len(DECODER.atom_types)
    u = shifts.shape[0] * len(edges)
    first = np.broadcast_to(edges[:, 0], inside.shape) + n*np.arange(27)[:, None]
    second = edges[None, :, 1] + n*dest
    d = np.bincount(np.r_[first[inside], second[inside]], minlength=n*27)
    assert inside.size == u
    return d[d > 0]


def timed(fn, key, after=None):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        start = time.perf_counter()
        try:
            output = fn(*args, **kwargs)
        finally:
            ACTIVE[key] = ACTIVE.get(key, 0.) + time.perf_counter() - start
        if after:
            after(output)
        return output
    return call


def neighbors(output):
    deg = exact_degrees()
    listed = np.fromstring(output[0].splitlines()[21], sep=" ", dtype=int)
    if not np.array_equal(np.minimum(deg, 19), listed):
        raise RuntimeError("independent neighbor counts differ from native table")
    ACTIVE.update(supercell_atoms=len(deg), max_supercell_degree=int(deg.max()),
                  truncated_atoms=int((deg > 19).sum()), dropped_incidences=int(np.maximum(deg-19,0).sum()))


def coordinates(output):
    global FIRST_COORD
    if FIRST_COORD is None:
        FIRST_COORD = time.perf_counter()


def handoff(structure):
    ACTIVE["hand"] = structure
    ACTIVE["handoff_time"] = time.perf_counter()
    raise RuntimeError("P6 Stage 2 handoff, do not call a relaxer")


def fit(function, x0, **kwargs):
    global DATA, GRADS
    GRADS = []
    start = time.perf_counter()
    n = len(x0)
    ACTIVE["dimension"] = n
    ACTIVE["obj_count"] = 0
    ACTIVE["obj_s"] = 0.
    ACTIVE["obj_diff_count"] = 0
    ACTIVE["obj_diff_s"] = 0.
    ACTIVE["in_gradient"] = False

    def objective(x, *args):
        start_obj = time.perf_counter()
        try:
            return function(x, *args)
        finally:
            elapsed = time.perf_counter() - start_obj
            ACTIVE["obj_count"] += 1
            ACTIVE["obj_s"] += elapsed
            if ACTIVE["in_gradient"]:
                ACTIVE["obj_diff_count"] += 1
                ACTIVE["obj_diff_s"] += elapsed

    result = NATIVE_FIT(objective, x0, **kwargs)
    ACTIVE["lbfgs_s"] = time.perf_counter() - start
    end, value, info = result
    ACTIVE.update(nit=info["nit"], warnflag=info["warnflag"], task=info["task"],
                  scipy_nfev=info["funcalls"], final_objective=float(value),
                  observed_njev=len(GRADS), numerical_gradient_s=sum(g["seconds"] for g in GRADS),
                  fd_min=min(g["calls"] for g in GRADS), fd_max=max(g["calls"] for g in GRADS))
    if ACTIVE["obj_count"] != info["funcalls"] or ACTIVE["obj_diff_count"] != sum(g["calls"] for g in GRADS):
        raise RuntimeError("objective counters disagree")
    if ACTIVE["keep_args"]:
        DATA = {"start":x0, "end":end, "kwargs":kwargs}
    return result


NATIVE_FIT = core.fmin_l_bfgs_b
NATIVE_REFRESH = ScalarFunction._update_grad


def gradient_refresh(self):
    if ACTIVE is None or GRADS is None or self.g_updated:
        return NATIVE_REFRESH(self)
    begin = time.perf_counter()
    count = ACTIVE.get("obj_count", 0)
    ACTIVE["in_gradient"] = True
    try:
        return NATIVE_REFRESH(self)
    finally:
        ACTIVE["in_gradient"] = False
        GRADS.append({"calls":ACTIVE["obj_count"]-count, "seconds":time.perf_counter()-begin,
                      "scipy_ngev": self.ngev})


def init():
    global DECODER
    DECODER = core.SLICES(graph_method="econnn", relax_model="none")
    DECODER.relax = DECODER.relax_large_cell1 = DECODER.relax_large_cell2 = handoff
    DECODER.get_nbf_blist = timed(DECODER.get_nbf_blist, "neighbors_s", neighbors)
    DECODER.get_inner_p_target = timed(DECODER.get_inner_p_target, "target_s")
    DECODER.get_coordinates = timed(DECODER.get_coordinates, "coordinates_s", coordinates)
    core.run_gfnff_helper = timed(core.run_gfnff_helper, "gfnff_s")
    core.fmin_l_bfgs_b = fit
    ScalarFunction._update_grad = gradient_refresh


def json_numpy(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def case(job):
    global ACTIVE, GRADS, DATA, FIRST_COORD
    r, entry = job
    ACTIVE, GRADS, DATA, FIRST_COORD = {"keep_args":entry["prototype"]}, None, None, None
    t_init = time.perf_counter()
    cpu = time.process_time()
    state = entry | {"status":"FAILED"}
    np.random.seed(entry["seed"])
    native_log = io.StringIO()
    try:
        with contextlib.redirect_stdout(native_log), contextlib.redirect_stderr(native_log):
            DECODER.unstable_graph = False
            DECODER.from_SLICES(r["SLICES"], strategy=4, fix_duplicate_edge=True)
            start = time.perf_counter()
            stages, fallback = DECODER.to_structures()
        if len(stages) != 2 or "hand" not in ACTIVE or ACTIVE["hand"] is not stages[-1] or fallback != 0:
            raise RuntimeError("missing Stage 2 handoff")
        if DATA is not None:
            DATA.update({"stage1":stages[0].as_dict(), "stage2":stages[1].as_dict()})
        state["status"] = "SOLVER" if GRADS is not None else "BYPASS_NO_COCYCLE"
        state["stage1_s"] = FIRST_COORD - start
        state["barycentric_excluding_targets_s"] = state["stage1_s"] - ACTIVE["target_s"]
        state["stage2_s"] = ACTIVE["handoff_time"] - FIRST_COORD
        state["stage12_s"] = ACTIVE["handoff_time"] - start
    except Exception:
        state["exception"] = traceback.format_exc()
    state.update({k:v for k,v in ACTIVE.items() if k not in ("hand", "handoff_time", "keep_args", "in_gradient")})
    state.update(cpu_s=time.process_time()-cpu, row_wall_s=time.perf_counter()-t_init,
                 worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 native_log=native_log.getvalue()[-3000:])
    if GRADS is not None:
        state["scipy_njev"] = GRADS[-1]["scipy_ngev"]
    ACTIVE = None
    return state, GRADS, DATA


def write_row(handle, value):
    handle.write(json.dumps(value, default=json_numpy, allow_nan=False)+"\n")
    handle.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=CONFIG["baseline_workers"])
    parser.add_argument("--smoke", action="store_true")
    opt = parser.parse_args()
    rows, manifest = sampling_plan()
    dest = ROOT / "profiling"
    if opt.smoke:
        dest /= "smoke"
        dest.mkdir()
        indices = [i for i,r in enumerate(manifest) if r["prototype"]][:3]
        rows, manifest = [rows[i] for i in indices], [manifest[i] for i in indices]
    records = []
    dump(dest / "input_manifest.json", manifest)
    begun = time.perf_counter()
    # Spawn once per worker, then each input gets a forked worker lifetime to
    # measure per-case peak RSS without carryover from previous cases.
    context = mp.get_context("fork")
    init()
    with context.Pool(opt.workers, maxtasksperchild=1) as pool, \
            (dest / "baseline_raw.jsonl").open("x") as raw, \
            (dest / "gradient_event_raw.jsonl").open("x") as trace, \
            gzip.open(dest / "solver_inputs.jsonl.gz", "xt") as snapshots:
        for i, (row, events, snapshot) in enumerate(pool.imap(case, zip(rows, manifest), chunksize=1),1):
            records.append(row)
            write_row(raw, row)
            if events is not None:
                write_row(trace, {"id":row["id"],"events":events})
            if snapshot:
                write_row(snapshots, {"id":row["id"],"input":snapshot})
            if i % 25 == 0 or opt.smoke:
                print(i,row["id"],row["status"],round(time.perf_counter()-begun,2),flush=True)
    dump(dest / "baseline_receipt.json", {"count":len(records),
         "status":dict(Counter(r["status"] for r in records)), "worker_count":opt.workers,
         "wall_seconds":time.perf_counter()-begun})
    assert all(r.get("scipy_njev")==r.get("observed_njev") for r in records)


if __name__ == "__main__":
    main()

