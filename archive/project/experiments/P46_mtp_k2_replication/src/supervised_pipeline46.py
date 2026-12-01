"""Retain the frozen CPU evaluator while isolating an uninterruptible native call."""
from collections import deque
from multiprocessing import get_context
from multiprocessing.connection import wait
import os
from pathlib import Path
import resource
import signal
import time

import sys
root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "repositories/SLICES-v4.0.2/src"))
import slices.core
from reaudit28 import unavailable
from structure_eval import calculate, init, mkdir_output, p14


def run_worker(conn, scratch, cpus):
    os.setsid()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.sched_setaffinity(0,set(cpus))
    init(scratch)
    conn.send(("ready",os.getpid()))
    while True:
        payload=conn.recv()
        if payload is None:
            return
        directory,row,submitted=payload
        start=time.process_time()
        queued=time.monotonic()-submitted
        outcome=calculate((str(directory),row))
        conn.send(("result",dict(outcome,queue_wait_s=queued,worker_cpu_s=time.process_time()-start,
                 worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,worker_pid=os.getpid())))


class Pipeline:
    def __init__(self, directory, workers, slots, cpus):
        self.directory=directory
        self.cpus=cpus
        self.context=get_context("spawn")
        self.opened=set()
        self.records=[]
        self.pending=deque()
        self.workers=[]
        self.slots=slots
        self.events=[]
        self.root_clock=time.monotonic()
        directory.mkdir(parents=True)
        for _ in range(workers):
            self.spawn()
        while not all(w["ready"] for w in self.workers):
            self.pump(.5)
        self.warm_seconds=time.monotonic()-self.root_clock

    def spawn(self):
        receive,send=self.context.Pipe()
        child=self.context.Process(target=run_worker,args=(send,self.directory,self.cpus))
        child.start()
        send.close()
        self.workers.append(dict(conn=receive,proc=child,ready=False,current=None,since=time.monotonic()))

    def retire(self,w):
        proc=w["proc"]
        if proc.is_alive() and w["ready"] and os.getpgid(proc.pid)==proc.pid:
            os.killpg(proc.pid,signal.SIGTERM)
            proc.join(2)
            if proc.is_alive() and os.getpgid(proc.pid)==proc.pid:
                os.killpg(proc.pid,signal.SIGKILL)
        elif proc.is_alive():
            proc.terminate()
        proc.join(4)
        w["conn"].close()
        self.workers.remove(w)

    def pump(self, seconds):
        conns={w["conn"]:w for w in self.workers}
        for conn in wait(conns,timeout=seconds):
            w=conns[conn]
            message,answer=conn.recv()
            if message=="ready":
                assert answer==w["proc"].pid
                assert os.getpgid(answer)==answer
                w["ready"]=True
            else:
                assert message=="result" and w["current"] is not None
                assert answer["sample_id"]==w["current"][1]["sample_id"]
                self.records.append(answer)
                w["current"]=None
        now=time.monotonic()
        for w in list(self.workers):
            if not w["ready"] and now-w["since"]>240:
                raise TimeoutError("CPU worker failed to initialize within 240 s")
            if not w["proc"].is_alive():
                raise RuntimeError(f"CPU worker {w['proc'].pid} exited unexpectedly")
            # Frozen backend has a 90 s reconstruction alarm. This watchdog is a
            # last resort for a native call which refuses to return to Python.
            if w["current"] is not None and now-w["since"]>105:
                folder,row,when=w["current"]
                self.events.append(dict(status="EXTERNAL_TIMEOUT",pid=w["proc"].pid,request=row["sample_id"],
                     path=str(folder),wall_s=now-w["since"],backend_alarm_s=90))
                print("External native timeout",self.events[-1],flush=True)
                failed=unavailable(row,"RECONSTRUCTION_EXTERNAL_TIMEOUT")
                syntax=p14.syntax(row["slices"])
                self.records.append(dict(failed,syntax_valid=syntax,parse_status="UNOBSERVED_TIMEOUT",
                    native_graph_status="UNOBSERVED_TIMEOUT",worker_cpu_s=0.,queue_wait_s=w["since"]-when,
                    error="Frozen 90 s native alarm did not return; process isolated after 105 s",
                    cpu_watchdog_wall_s=now-w["since"]))
                self.retire(w)
                self.spawn()
        for w in self.workers:
            if self.pending and w["ready"] and w["current"] is None:
                w["current"]=self.pending.popleft()
                w["since"]=time.monotonic()
                w["conn"].send(w["current"])

    def send(self,directory,row):
        if directory not in self.opened:
            mkdir_output(directory)
            self.opened.add(directory)
        row=dict(row,evidence_dir=str(directory))
        if row["readout_status"]!="OK":
            self.records.append(dict(unavailable(row,row["readout_status"]),worker_cpu_s=0.,queue_wait_s=0.))
            return
        while len(self.pending)+sum(w["current"] is not None for w in self.workers)>=self.slots:
            self.pump(.1)
        self.pending.append((directory,row,time.monotonic()))
        self.pump(0)

    def drain(self):
        while self.pending or any(w["current"] is not None for w in self.workers):
            self.pump(.2)
        out=sorted(self.records,key=lambda r:r["sample_id"])
        self.records=[]
        return out

    def close(self):
        for w in list(self.workers):
            if w["ready"] and w["current"] is None:
                try:
                    w["conn"].send(None)
                    w["proc"].join(1)
                except (BrokenPipeError,EOFError):
                    pass
            self.retire(w)
