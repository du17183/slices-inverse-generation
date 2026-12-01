"""Host guard and GPU usage logs shared by both P30 entrypoints."""
import csv
import os
import subprocess
from threading import Event,Thread
import time

import torch
from io30 import D


def query(args):
    return str(subprocess.check_output(["nvidia-smi",*args,"--format=csv,noheader,nounits"],text=True))


class GPU:
    def __init__(self,uuid,log):
        self.uuid=uuid
        self.begin=time.monotonic()
        self.closed=Event()
        self.error=None
        self.info=self.gpu_info()
        assert self.info[0]==uuid and self.info[1]=="NVIDIA H20"
        assert (int(self.info[2]),int(self.info[3]))==(0,0)
        self.assert_owner(first=True)
        assert os.environ["CUDA_VISIBLE_DEVICES"]==uuid
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid)==uuid[4:]
        self.thread=Thread(target=self.monitor,args=(log,),daemon=True)
        self.thread.start()

    def gpu_info(self):
        return next(csv.reader([query(["-i",self.uuid,"--query-gpu=uuid,name,memory.used,utilization.gpu"]).strip()],
                               skipinitialspace=True))

    def assert_owner(self,first=False):
        alive=set(query(["-i",self.uuid,"--query-compute-apps=pid"]).split())
        if not alive <= (set() if first else {str(os.getpid())}):
            raise RuntimeError(f"External process on {self.uuid}: {alive}")

    def monitor(self,log):
        try:
            with log.open("x",newline="") as f:
                w=csv.writer(f)
                w.writerow(["seconds","uuid","name","memory_mib","utilization"])
                while not self.closed.is_set():
                    self.assert_owner()
                    w.writerow([time.monotonic()-self.begin,*self.gpu_info()])
                    f.flush()
                    self.closed.wait(1.)
        except Exception as failure:
            self.error=failure

    def validate(self):
        if self.error is not None:
            raise RuntimeError("P30 resource monitor STOP") from self.error
        if self.elapsed()>D["gpu_hard_seconds_each"]:
            raise TimeoutError("P30 card wall limit")

    def finish(self):
        self.closed.set()
        self.thread.join(5.)

    def elapsed(self):
        return time.monotonic()-self.begin
