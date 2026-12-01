"""Bounded request queue with frozen P14/P28 reconstruction and auditable timings."""
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from multiprocessing import get_context
import os
from pathlib import Path
import resource
import time

from io30 import jsonl
from reaudit28 import unavailable
from structure_eval import calculate, init, mkdir_output


def setup(scratch,cpus,worker_count):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    if cpus:
        os.sched_setaffinity(0,set(cpus))
    init(scratch)
    (scratch/f"ready_{os.getpid()}").touch(exist_ok=False)
    deadline = time.monotonic()+120
    while len(list(scratch.glob("ready_*")))<worker_count:
        if time.monotonic()>=deadline:
            raise TimeoutError(f"Worker warm-up timed out: {scratch}")
        time.sleep(.05)


def warm():
    return os.getpid()


def evaluate(args):
    path,row,submitted=args
    wait_s=time.monotonic()-submitted
    start=time.process_time()
    out=calculate((path,row))
    costs=resource.getrusage(resource.RUSAGE_SELF)
    return dict(out,queue_wait_s=wait_s,worker_cpu_s=time.process_time()-start,
                worker_peak_rss_kib=costs.ru_maxrss,worker_pid=os.getpid())


class Pipeline:
    def __init__(self, directory, workers, slots, cpus):
        directory.mkdir(parents=True)
        self.pending=set()
        self.slots=slots
        self.pool=ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn"),
            initializer=setup,initargs=(directory,cpus,workers))
        now=time.monotonic()
        futures=[self.pool.submit(warm) for _ in range(workers)]
        self.warm_seconds=time.monotonic()-now
        for f in futures:
            f.result()
        self.worker_pids=sorted(int(p.name.split("_")[-1]) for p in directory.glob("ready_*"))
        assert len(self.worker_pids)==workers
        self.warm_seconds=time.monotonic()-now
        self.opened=set()
        self.records=[]
        self.high_water=0

    def collect(self,block):
        if not self.pending:
            return
        if block:
            done,_=wait(self.pending,return_when=FIRST_COMPLETED)
        else:
            done={f for f in self.pending if f.done()}
        for f in done:
            self.records.append(f.result())
        self.pending.difference_update(done)

    def send(self,directory,row):
        if directory not in self.opened:
            mkdir_output(directory)
            self.opened.add(directory)
        row=dict(row,evidence_dir=str(directory))
        if row["readout_status"]!="OK":
            self.records.append(dict(unavailable(row,row["readout_status"]),worker_cpu_s=0.,queue_wait_s=0.))
            return
        self.collect(len(self.pending)>=self.slots)
        f=self.pool.submit(evaluate,(str(directory),row,time.monotonic()))
        self.pending.add(f)
        self.high_water=max(self.high_water,len(self.pending))

    def drain(self):
        while self.pending:
            self.collect(True)
        r=sorted(self.records,key=lambda row:row["sample_id"])
        self.records=[]
        return r

    def close(self):
        self.pool.shutdown()


def choose_cpus(offset,count):
    physical={}
    for cp in sorted(os.sched_getaffinity(0)):
        src=Path(f"/sys/devices/system/cpu/cpu{cp}/topology")
        key=tuple((src/name).read_text().strip() for name in ("physical_package_id","core_id"))
        physical.setdefault(key,cp)
    ordered=list(physical.values())
    return ordered[offset:offset+count]
