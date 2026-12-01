"""Deadline-driven CPU work with independently replaceable, isolated worker processes."""
from collections import deque
from dataclasses import dataclass
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import signal
import time


def child(conn, initializer, args, compute, affinity):
    os.setsid()
    if affinity is not None:
        os.sched_setaffinity(0,{affinity})
    try:
        initializer(*args)
    except Exception as exc:
        conn.send(('INIT_ERROR',repr(exc)))
        return
    conn.send(('READY',os.getpid()))
    while True:
        entry=conn.recv()
        if entry is None:
            return
        start=time.process_time()
        try:
            value=compute(entry)
            conn.send(('RESULT',value,time.process_time()-start))
        except Exception as exc:
            conn.send(('ERROR',repr(exc),time.process_time()-start))


@dataclass
class Slot:
    pipe: object
    process: object
    started: float
    ready: bool=False
    item: object=None


class Workers:
    def __init__(self,affinities,init,init_args,compute,limit,boot_limit=120.):
        self.ctx=mp.get_context('spawn')
        self.affinities=affinities
        self.init=init
        self.args=init_args
        self.compute=compute
        self.limit=limit
        self.boot_limit=boot_limit
        self.slots=[self.spawn(a) for a in affinities]
        self.queue=deque()

    def spawn(self, affinity):
        a,b=self.ctx.Pipe()
        proc=self.ctx.Process(target=child,args=(b,self.init,self.args,self.compute,affinity))
        proc.start()
        b.close()
        return Slot(a,proc,time.monotonic())

    @staticmethod
    def stop(slot):
        pid=slot.process.pid
        if slot.process.is_alive():
            try:
                # child() owns a session of its own. Fail closed if it died
                # or timed out before starting that isolated session.
                if os.getpgid(pid)==pid:
                    os.killpg(pid,signal.SIGTERM)
                else:
                    slot.process.terminate()
            except ProcessLookupError:
                pass
            slot.process.join(.5)
            if slot.process.is_alive():
                slot.process.kill()
                slot.process.join(2.)
        else:
            slot.process.join()
        slot.pipe.close()

    def send(self,value):
        self.queue.append(value)

    def tick(self,interval=.1):
        ready=wait([s.pipe for s in self.slots],timeout=interval)
        completed=[]
        for i,slot in enumerate(self.slots):
            if slot.pipe in ready:
                try:
                    result=slot.pipe.recv()
                except EOFError:
                    result=('PROCESS_LOST',None,None)
                mode=result[0]
                if mode=='READY':
                    assert not slot.ready and slot.item is None
                    slot.ready=True
                elif mode=='INIT_ERROR':
                    raise RuntimeError(result[1])
                elif mode in ('RESULT','ERROR'):
                    assert slot.item is not None
                    completed.append((slot.item,*result,time.monotonic()-slot.started,slot.process.pid))
                    slot.item=None
                elif mode=='PROCESS_LOST' and slot.ready:
                    if slot.item is not None:
                        completed.append((slot.item,mode,None,None,time.monotonic()-slot.started,slot.process.pid))
                    self.stop(slot)
                    self.slots[i]=self.spawn(self.affinities[i])
                    continue
                else:
                    raise RuntimeError(f'Unexpected watchdog message {mode}')
            elapsed=time.monotonic()-slot.started
            if not slot.ready and elapsed>=self.boot_limit:
                raise TimeoutError(f'CPU backend initialization exceeded {self.boot_limit} sec')
            if slot.item is not None and elapsed>=self.limit:
                completed.append((slot.item,'WATCHDOG_TIMEOUT',None,None,elapsed,slot.process.pid))
                self.stop(slot)
                self.slots[i]=self.spawn(self.affinities[i])
                continue
            if self.queue and slot.ready and slot.item is None:
                slot.item=self.queue.popleft()
                slot.started=time.monotonic()
                slot.pipe.send(slot.item)
        return completed

    def close(self):
        for slot in self.slots:
            self.stop(slot)

    def awake(self):
        return any(slot.item is not None for slot in self.slots) or bool(self.queue)
