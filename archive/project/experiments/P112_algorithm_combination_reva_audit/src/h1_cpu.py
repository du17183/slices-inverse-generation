import numpy as np
import torch
from core112 import *
from common97 import native_model
from comb112 import build_specs,dense_check
from inference.scheduler_interface import SchedulerConfig
from benchmark import p16
from scheduling112 import Scheduler112

def main():
    check_pre()
    q=read(M/"combination_lock.json")
    cfg=q["config"]
    inp=(E/"P108_b2_grouped_prefix_drift"/cfg["files"]["vocabulary"]).resolve()
    checked(inp,cfg["service"]["vocabulary_sha256"])
    g=p16.p15.Grammar(read(inp)); torch.set_num_threads(1)
    records=[]
    for f in q["models"]:
        if f["training_seed"]!=9301:continue
        m=native_model(f)
        cf=SchedulerConfig(**(cfg["service"]|{"checkpoint_sha256":f["sha256"]}))
        s=Scheduler112(m,g,cf,"cpu",trace=True)
        # 22 requests force reuse of slots, as well as mixed positions.
        req=build_specs(roster("pilot"),f,"pilot")[:22]
        with torch.inference_mode():
            for r in req:s.submit_request(r)
            while s.waiting or s.active:s.schedule_iteration()
            out=s.collect_metrics()
            parity=dense_check(m,g,out["records"],s.trace,count=4)
        assert out["request_count"]==22 and m.training is False
        records.append(dict(arm=f["method"],parity=parity,raw_requests=22))
        print(records[-1],flush=True)
    save(M/"B2_CPU_gate.json",dict(status="PASS",checks=records))
if __name__=="__main__":main()
