"""Reconstruct complete cells without waiting behind a resource-blocked GPU cell."""
from collections import Counter
import os
import time

from eval45 import Matcher, add_structures
from pipeline30 import choose_cpus
from supervised_pipeline46 import Pipeline
from study47 import DATA, HERE, PLAN, data, dump, root, weight_path


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    cpus = choose_cpus(PLAN["cpu_core_offset"], PLAN["cpu_workers"])
    assert len(cpus) == PLAN["cpu_workers"]
    os.sched_setaffinity(0, set(cpus))
    roster = data(DATA / "roster.json")
    cells = [(item["arm"], decode) for item in data(DATA / "operation_order.json")
             for decode in item["decodes"]]
    start = time.monotonic()
    pool = None
    done = []
    missing = []
    try:
        for arm, decode in cells:
            cell = root(arm) / decode
            if not (cell / "decode_timing.json").is_file():
                missing.append(dict(arm=arm, decode=decode))
                continue
            timing = data(cell / "decode_timing.json")
            raw = data(cell / "raw.json")
            _, identity, step = weight_path(arm)
            assert timing["weight_sha"] == identity and timing["model_step"] == step
            assert not timing["future_heads_called"]
            assert len(raw) == len(roster) == PLAN["gen_count"] == timing["requests"]
            for row, ref in zip(raw, roster, strict=True):
                assert (row["request_id"], row["rng_seed"]) == (ref["request_id"], ref["rng"])
            if (cell / "outcomes.json").is_file():
                results = data(cell / "outcomes.json")
                assert (cell / "cpu_timing.json").is_file() and (cell / "matching.json").is_file()
                assert [r["request_id"] for r in results] == [r["request_id"] for r in raw]
            else:
                if pool is None:
                    pool = Pipeline(HERE / "runtime/eval_readiness", len(cpus), len(cpus) * 2, cpus)
                    matcher = Matcher()
                t = time.monotonic()
                for row in raw:
                    pool.send(cell / "reconstruction", row)
                results = sorted(pool.drain(), key=lambda r: r["candidate_id"])
                assert [r["candidate_id"] for r in results] == list(range(len(raw)))
                dump(cell / "reconstruction.json", results)
                dump(cell / "cpu_timing.json", dict(seconds=time.monotonic() - t,
                     worker_service=sum(r["worker_cpu_s"] for r in results),
                     status_counts=dict(Counter(r["status"] for r in results))))
                add_structures(results, cell, matcher)
                if pool.events:
                    dump(cell / "cpu_watchdog_events.json", pool.events.copy())
                    pool.events.clear()
            done.append(dict(arm=arm, decode=decode, rows=len(results), unique=sum(r["unique"] for r in results)))
            print(arm, decode, len(results), done[-1]["unique"], flush=True)
    finally:
        if pool is not None:
            pool.close()
    complete = not missing
    dump(DATA / ("cpu_receipt.json" if complete else "cpu_partial_receipt.json"),
         dict(status="PASS" if complete else "PARTIAL", start_policy="complete cells in frozen order, separate CPU segment",
              wall_s=time.monotonic() - start, cores=cpus, workers=len(cpus), cells=done, missing=missing,
              warm_s=pool.warm_seconds if pool is not None else 0))


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        dump(DATA / "cpu_readiness_failure.json", dict(error=repr(exc)))
        raise
