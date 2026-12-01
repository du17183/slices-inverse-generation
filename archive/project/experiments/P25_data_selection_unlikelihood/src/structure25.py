"""Run frozen P14 reconstruction under the P17 instrumentation."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

from common25 import HERE, write
from train_ul25 import ARMS, SEED, UL
from structure_eval import calculate, init, input_rows, mkdir_output


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    scratch=HERE/"runtime/reconstruct"
    scratch.mkdir()
    jobs={}
    started=time.monotonic()
    pending={HERE/"runs"/str(SEED)/arm/"generation"/f"{dec}_{i}"
             for arm in ARMS for dec in ("C0","C2")
             for i in range(UL["generation_n"]//UL["generation_batch"])}
    with ProcessPoolExecutor(max_workers=20,initializer=init,initargs=(scratch,)) as pool:
        while pending or jobs:
            for key in sorted(pending):
                if not key.with_suffix(".jsonl").is_file():
                    continue
                out=key/"evaluation"
                mkdir_output(out)
                rows=input_rows(key)
                assert len(rows)==UL["generation_batch"]
                jobs[out]=[pool.submit(calculate,(str(out),row)) for row in rows]
                pending.remove(key)
            done=[key for key,fs in jobs.items() if all(f.done() for f in fs)]
            for out in done:
                rows=[f.result() for f in jobs.pop(out)]
                write(out/"outcomes.json",rows)
                print(out.relative_to(HERE),sum(x["reasonable"] for x in rows),flush=True)
            if not done:
                status=HERE/"logs/generation_exit.txt"
                if pending and status.is_file():
                    raise RuntimeError(f"Generation ended with {len(pending)} missing batches")
                time.sleep(1)
    write(HERE/"data/structure_receipt.json",dict(seconds=time.monotonic()-started,workers=20))


if __name__=="__main__":
    main()
