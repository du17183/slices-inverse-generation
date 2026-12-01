"""An OS-level deadline for connected geometry, including uninterruptible Python signal delivery."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic,sleep

from evidence96 import D,cpu,dump,hash_text,read


class GeometryDeadline:
    """Each launcher owns exactly one isolated CPU process and cleans it on timeout."""
    def __init__(self, base, *, mock=False):
        self.base=base
        self.mock=mock
        self.process=None
        self.session=None

    def __enter__(self):
        return self

    def __exit__(self, exc, typ, tb):
        self.stop()

    def stop(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            os.killpg(self.process.pid,signal.SIGTERM)
            try:
                self.process.wait(.2)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid,signal.SIGKILL)
                self.process.wait(1)
        self.process.stdin.close()
        self.process=None

    def await_file(self, target, deadline):
        while monotonic()<deadline:
            if target.is_file():
                return True
            if self.process.poll() is not None:
                raise RuntimeError(f"CPU geometry process died, inspect {self.session}")
            sleep(min(.025,max(0.,deadline-monotonic())))
        return False

    def start(self):
        cpu()
        self.base.mkdir(parents=True,exist_ok=True)
        self.session=Path(mkdtemp(dir=self.base,prefix="lane_"))
        with (self.session/"worker.log").open("x") as log:
            self.process=subprocess.Popen([sys.executable,"-u",__file__,str(self.session), "mock" if self.mock else "cpu"],
                stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True,start_new_session=True,cwd=self.session)
        if not self.await_file(self.session/"ready",monotonic()+120.):
            self.stop()
            raise RuntimeError(f"CPU geometry initialization exceeded its separate limit: {self.session}")

    def call(self, raw, seed, index, folder, *, certificate=None, timeout_s=90.):
        if not self.mock and timeout_s!=90.:
            raise ValueError("The frozen timeout is 90 seconds")
        if self.process is None:
            self.start()
        folder=Path(folder).resolve()
        folder.mkdir(parents=True,exist_ok=True)
        receipt=folder/"guarded_result.json"
        if receipt.exists() or (folder/"deadline.json").exists():
            raise FileExistsError("Refusing to overwrite a finished geometry job")
        job=dict(raw=raw,seed=seed,index=index,folder=str(folder),certificate=certificate)
        began=monotonic()
        self.process.stdin.write(json.dumps(job)+"\n")
        self.process.stdin.flush()
        finished=self.await_file(receipt,began+timeout_s)
        if finished:
            out=read(receipt)
        else:
            stopped_at=monotonic()
            self.stop()
            out=dict(status="TIMEOUT",input_sha256=hash_text(raw),cif=None,geometry_endpoint=False,
                     diagnostics=dict(external_wall_s_at_detection=stopped_at-began,hard_limit_s=timeout_s,
                              dedicated_process_reaped=True,worker_stream=str(self.session/"worker.log"),
                              release_wall_s=monotonic()-began))
            dump(folder/"deadline.json",out)
        return out


def worker(folder, mode):
    cpu()
    if mode=="cpu":
        from reconstruction_backend import CpuGeometry, ReconstructionBackend
        e=ReconstructionBackend(folder)
        e.geometry=CpuGeometry(folder,e.config)
    (folder/"ready").write_text(mode)
    for line in sys.stdin:
        job=json.loads(line)
        out=Path(job["folder"])
        if mode=="mock":
            if job["raw"]=="BLOCK":
                signal.signal(signal.SIGTERM,signal.SIG_IGN)
                sleep(60.)
            result=dict(status="MOCK_READY",input_sha256=hash_text(job["raw"]))
        else:
            result=e.reconstruct(job["raw"],seed=job["seed"],index=job["index"],folder=out,certificate=job["certificate"])
        dump(out/"guarded_result.json",result)


if __name__=="__main__":
    worker(Path(sys.argv[1]).resolve(),sys.argv[2])
