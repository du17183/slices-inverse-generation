"""Use the frozen reconstructor with one worker pool across the independent cohorts."""
from collections import Counter
import os
from pathlib import Path
import signal
import sys
from common87 import ROOT,RUNS,directory,read,dump,sha

def link(source,alias):
    source.mkdir(parents=True,exist_ok=True)
    alias.parent.mkdir(parents=True,exist_ok=True)
    if not alias.is_symlink():
        alias.symlink_to(source,target_is_directory=True)
    assert source.resolve()==alias.resolve()

def main():
    phase,*items=sys.argv[1:]
    seeds=tuple(map(int,items))
    assert set(seeds)<=set(RUNS) and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    import reconx
    pool=ROOT/"reconstruction_queues"/phase
    rec=pool/"reconstruction"
    rec.mkdir(parents=True,exist_ok=True)
    cases={}
    counts={}
    for s in seeds:
        p=directory(s)/phase
        cfg=p/"configs/cases.json"
        lock=read(cfg.with_name("execution_lock.json"))
        assert sha(cfg)==lock["cases_sha256"]
        counts[s]=lock["requests_per_case"]
        keys=tuple(read(cfg))
        assert keys
        for key in keys:
            aid=f"{s}-{key}"
            cases[aid]=(s,key)
            link(p/"generation"/key,pool/"generation"/aid)
            link(p/"reconstruction/results"/key,rec/"results"/aid)
    assert len(set(counts.values()))==1
    dump(pool/"configs/execution_lock.json",dict(requests_per_case=next(iter(counts.values()))))
    dump(pool/"cohort_case_mapping.json",cases)
    def stop(*_):
        raise KeyboardInterrupt("P87 shared reconstruction worker pool stopped")
    signal.signal(signal.SIGTERM,stop)
    reconx.OUT=pool
    reconx.CASES=tuple(cases)
    pick=reconx.choose_cpus
    reconx.choose_cpus=lambda offset,count:pick(offset,66)
    sys.argv=[sys.argv[0],"formal"]
    reconx.main()
    global_receipt=read(rec/"formal_receipt.json")
    for s in seeds:
        d=directory(s)/phase/"reconstruction"
        targeted=[key for seed,key in cases.values() if seed==s]
        lookup=dict()
        n=0
        for key in targeted:
            paths=sorted((d/"results"/key).glob("*.json"))
            assert len(paths)==counts[s]
            for event in paths:
                row=read(event)
                assert row["sample_id"].startswith(f"P87:{s}:{phase}:{key}:")
                lookup.setdefault(key,Counter())[row["status"]]+=1
                n+=1
        summed=sum(lookup.values(),Counter())
        dump(d/"formal_receipt.json",dict(n=n,total=n,counts=dict(summed),wall_s=global_receipt["wall_s"],
             n_workers=global_receipt["n_workers"],timeout_s=90,scope="shared worker pool wall-clock",
             pooled_receipt=str(rec/"formal_receipt.json")))
    print("RECONSTRUCTION QUEUE COMPLETE",phase,seeds,global_receipt["n"],flush=True)

if __name__=="__main__":
    main()
