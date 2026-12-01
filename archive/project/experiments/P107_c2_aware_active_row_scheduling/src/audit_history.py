import csv
import importlib.metadata as md
import platform
import statistics
from collections import Counter, defaultdict
from common107 import *

UNKNOWN = "NOT AVAILABLE"
def main():
    p = stage(104)
    index = {row.split("  ",1)[1].removeprefix("./"): row.split("  ",1)[0]
             for row in (p / "SHA256SUMS").read_text().splitlines()}
    sources = []
    def check(path):
        raw = sha(path)
        expected = index[str(path.relative_to(p))]
        if raw != expected:
            raise ValueError(f"Frozen SHA mismatch {path}")
        sources.append(dict(path=str(path.relative_to(PROJECT)), sha256=raw))
        return read(path) if path.suffix == ".json" else path
    timelines, lifecycle, iters = [], [], []
    per_condition = defaultdict(list)
    states = Counter()
    for path in sorted((p / "generated").glob("*" + "/block_*.json")):
        packet = check(path)
        timing = packet["timing"]
        items = packet["records"]
        width = len(items)
        steps = timing["physical_steps"]
        assert width == timing["requests"] == 20 and steps == 415 and width * steps == timing["calculated_row_tokens"]
        times = []
        for i, r in enumerate(items):
            eos = r["first_eos"]
            dead = r["dead_step"]
            assert len(r["token_ids"]) == steps
            assert eos is None or r["token_ids"][eos] == r["token_ids"][-1]
            # The historical loop runs the model first, then detects a dead prefix.
            actual = eos + 1 if eos is not None else steps
            kind = "C2_TERMINATED" if dead is not None else "EOS_FINISHED" if eos is not None else "TOKEN_LIMIT"
            if dead is not None:
                assert eos == dead
            states[kind] += 1
            times.append(actual)
            if eos is not None and dead is None:
                per_condition[r["target_system"]].append(actual)
            lifecycle.append(dict(block=str(path.relative_to(p)), row=i, sample_id=r["sample_id"], request_id=r["request_id"],
                system=r["target_system"], first_eos_index=eos, dead_step=dead, terminal_step=actual,
                terminal_reason=kind, readout_status=r["readout_status"], post_terminal_rows=steps-actual,
                start_wall=UNKNOWN, end_wall=UNKNOWN, kv_free_wall=UNKNOWN, rng_mode="shared batch seed"))
        for step in range(1, steps+1):
            active = sum(t >= step for t in times)
            iters.append(dict(block=str(path.relative_to(p)), iteration=step, physical_B=width, active_B=active,
                              executed_after_terminal=width-active, wall_s=UNKNOWN, gpu_kernel_s=UNKNOWN))
        timelines.append(dict(path=str(path.relative_to(p)), case=path.parent.name, block=path.name, rows=width,
             gpu_events_s=timing["gpu_event_s"], gpu_events_definition="stream interval not kernel sum",
             prefill_calls=1, prefill_rows=width, prefill_s=UNKNOWN, decode_iterations=steps,
             executed_rows=steps*width, active_rows=sum(times), wasted_rows=steps*width-sum(times),
             stop_last_wasted_rows=width*(steps-max(times)), prototype_stop_last_step=max(times),
             cpu_mask_s=timing["mask_cpu_s"], cpu_state_s=timing["update_cpu_s"], batch_wall_s=timing["wall_s"],
             gpu_accounted_segment_s=timing["held_segment_s"], sampling_s=UNKNOWN,
             cache_bytes_end=timing["kv_bytes"], cache_management_s=UNKNOWN, kv_alloc_timestamps=UNKNOWN,
             profile_kernel_times=UNKNOWN, shared_batch_seed=items[0]["rng_seed"]))
    assert len(timelines) == 90 and len(lifecycle) == 1800 and len(iters) == 37350
    sums = {k:sum(x[k] for x in timelines)
            for k in ("executed_rows","active_rows","wasted_rows","stop_last_wasted_rows","gpu_events_s",
                      "cpu_mask_s","cpu_state_s","batch_wall_s","gpu_accounted_segment_s","prefill_rows")}
    assert sums["executed_rows"] == 747000 and sums["active_rows"] == 375824
    assert sum(r["executed_after_terminal"] for r in iters) == sums["wasted_rows"]
    summary = dict(count=90, requests=1800, terminal_states=states, sums=sums,
                   wasted_fraction=sums["wasted_rows"]/sums["executed_rows"], unavailable_but_distinct=[
                   "per request/iteration timestamps", "kernel execution-only time", "cache movement cost",
                   "saved compute and wall time for alternative hardware schedules"],
                   per_system_median_steps={k:statistics.median(v) for k,v in per_condition.items()})
    f = check(p/"reports/P104_generation_all_requests.csv")
    with f.open(newline="") as h:
        records = list(csv.DictReader(h))
    assert len(records)==1800 and {x["sample_id"] for x in records}=={r["sample_id"] for r in lifecycle}
    summary["downstream_archived_p96_states"] = Counter(x["status"] for x in records)
    summary["parse_or_native_reject_after_valid_readout"] = sum(x["normal_readout"]=="True" and x["graph_native"]=="False" for x in records)
    for name in ("P96","ALIGNN","P0","matching"):
        summary[f"concurrent_pipeline_{name}_s"] = check(p/f"manifests/P104_{name}_done.json")["wall_s"]
    emit(REPORT/"P107_historical_batch_timeline.csv",timelines)
    emit(LOG/"historical_request_lifecycle.csv",lifecycle)
    emit(LOG/"historical_iteration_recovered.csv",iters)
    emit(MANIFEST/"historical_input_hashes.csv",sources)
    save(MANIFEST/"history_summary.json",summary)
    runtime={}
    for name in ("torch","numpy","vllm","sglang","transformers","flash-attn","triton"):
        try: runtime[name]=md.version(name)
        except md.PackageNotFoundError: runtime[name]="not installed in frozen environment"
    save(LOG/"host_cpu_metadata.json",dict(host=platform.node(),python=platform.python_version(),packages=runtime))

if __name__=="__main__":
    main()

