import dataclasses
import os
import tempfile
import time
import unittest
from pathlib import Path
import torch
from common108 import *
from b2_scheduler_adapter import validate_engine_sources
from inference.scheduler_interface import Scheduler, SchedulerConfig
from benchmark import run_phase,compare
from cpu_tests import Contract, GRAMMAR, jobs, tiny
from request_state_manager import Status

LOCK=SchedulerConfig(checkpoint_sha256="a"*64,vocabulary_sha256="b"*64,c2_source_sha256="c"*64)
def drain(s):
    while s.active or s.waiting:s.schedule_iteration()

def logical(r):
    return [tuple(x[k] for k in ("request_id","token_ids","slices","first_eos","terminal","readout_status")) for x in r]

class Integration(unittest.TestCase):
    def test_locked_source_origin(self):
        self.assertGreater(len(validate_engine_sources()),10)

    def test_default_and_static_replay(self):
        specs=jobs(23)
        for mode in ("B0","B2"):
            m=tiny()
            conf=dataclasses.replace(LOCK,scheduler=mode)
            s=Scheduler(m,GRAMMAR,conf,trace=True)
            for j in specs:s.submit_request(j)
            drain(s)
            with torch.inference_mode():old=run_phase(mode,specs,m,GRAMMAR,torch.device("cpu"),trace=True)
            parity=compare(old,dict(records=s.records(),trace=s.trace),mode)
            self.assertTrue(all(x["equivalent"] for x in parity))
            self.assertEqual([x["physical_rows"] for x in s.metrics],[x["physical_rows"] for x in old["iterations"]])
            self.assertEqual([x["prefill_rows"] for x in s.metrics],[x["prefill_rows"] for x in old["iterations"]])
            save(D/f"wrapper_parity_{mode}.json",parity)
        self.assertEqual(LOCK.scheduler,"B2")

    def test_resume_queued_active_terminal(self):
        a=jobs(23)
        for mode in ("B0","B2"):
            m=tiny()
            config=dataclasses.replace(LOCK,scheduler=mode)
            pristine=Scheduler(m,GRAMMAR,config)
            for row in a:pristine.submit_request(row)
            for i in range(12):pristine.schedule_iteration()
            pristine.cancel_request("mock-0")
            pristine.schedule_iteration()
            path=Path(os.environ["TMPDIR"])/f"resume_{mode}.pt"
            if path.exists():path.unlink()
            key=pristine.checkpoint(path)
            resumed=Scheduler.restore(path,key,m,GRAMMAR,config)
            self.assertEqual(logical(resumed.records()),logical(pristine.records()))
            for i in range(10):
                pristine.schedule_iteration()
                resumed.schedule_iteration()
            self.assertEqual(logical(resumed.records()),logical(pristine.records()))
            drain(pristine)
            drain(resumed)
            self.assertEqual(logical(resumed.records()),logical(pristine.records()))
            self.assertEqual(resumed.records()[0]["terminal"],Status.CANCELLED.value)
            path.unlink()

    def test_corrupt_snapshot_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            m=tiny()
            s=Scheduler(m,GRAMMAR,LOCK)
            s.submit_request(jobs(1)[0])
            s.schedule_iteration()
            p=Path(d)/"checkpoint.pt"
            h=s.checkpoint(p)
            self.assertRaises(ValueError,Scheduler.restore,p,h,m,GRAMMAR,dataclasses.replace(LOCK,checkpoint_sha256="0"*64))
            with p.open("ab") as f:f.write(b"damage")
            self.assertRaises(ValueError,Scheduler.restore,p,h,m,GRAMMAR,LOCK)

    def test_dynamic_arrival_and_cancel(self):
        s=Scheduler(tiny(),GRAMMAR,LOCK)
        self.assertEqual(s.schedule_iteration(),())
        a=jobs(22)
        for j in a[:21]:s.submit_request(j)
        s.schedule_iteration()
        self.assertEqual(len(s.active),20)
        s.cancel_request("mock-0")
        s.submit_request(a[21])
        s.schedule_iteration()
        self.assertEqual(s.jobs["mock-20"].position,1)
        self.assertIsNone(s.jobs["mock-0"].slot)
        self.assertEqual(s.jobs["mock-21"].status,Status.QUEUED)
        s.cancel_request("mock-21")
        drain(s)
        self.assertEqual(len(s.records()),22)
        self.assertEqual(s.jobs["mock-21"].status,Status.CANCELLED)

    def test_model_runtime_failure_all_receipts(self):
        m=tiny()
        s=Scheduler(m,GRAMMAR,LOCK)
        for r in jobs(22):s.submit_request(r)
        def err(*args):raise RuntimeError("injected failure")
        handle=m.head.register_forward_hook(err)
        try:
            with self.assertRaises(RuntimeError):s.schedule_iteration()
        finally:handle.remove()
        self.assertTrue(all(r["terminal"]=="RUNTIME_ERROR" for r in s.records()))
        self.assertTrue(all(x is None for x in s.registry.owners))
        with self.assertRaises(RuntimeError):s.schedule_iteration()

    def test_duplicate_and_config_drift(self):
        s=Scheduler(tiny(),GRAMMAR,LOCK)
        r=jobs(1)[0]
        s.submit_request(r)
        self.assertRaises(ValueError,s.submit_request,r)
        self.assertRaises(ValueError,s.submit_request,r|{"request_id":"other","top_p":1})
        self.assertRaises(ValueError,s.finish_request,"mock-0",Status.EOS)
        self.assertRaises(ValueError,SchedulerConfig,scheduler="B3")

if __name__=="__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(1)
    load=unittest.defaultTestLoader
    gate=[]
    for key,cls in (("reused_p107",Contract),("p108_integration",Integration)):
        t=time.perf_counter()
        r=unittest.TextTestRunner(verbosity=2).run(load.loadTestsFromTestCase(cls))
        gate.append(dict(scope=key,n=r.testsRun,seconds=time.perf_counter()-t,passed=r.wasSuccessful(),
                         failures=[x.id() for x,_ in [*r.failures,*r.errors]]))
    save(M/"scheduler_cpu_gate.json",gate)
    raise SystemExit(not all(x["passed"] for x in gate))

