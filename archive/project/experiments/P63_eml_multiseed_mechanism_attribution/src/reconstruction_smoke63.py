"""CPU-only integration on the first four P63 benchmark C2 tapes."""
import os
import time
from p63 import H, read, write
from cpu_backend63 import configure
from reconstruct62 import compute, initializer, result
from watch62 import Workers
from pipeline30 import choose_cpus
from structure_eval import mkdir_output


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    configure()
    path=H/'reconstruction'/f'smoke_{time.time_ns()}'
    mkdir_output(path)
    rows=read('metrics/generation_bench_C2.json')['records'][:4]
    pool=Workers(choose_cpus(24,4),initializer,(path,),compute,90)
    started=time.monotonic()
    status={}
    try:
        for row in rows:
            pool.send(dict(row=row,destination=str(path)))
        while len(status)<4:
            for item,kind,packet,cpu,wall,pid in pool.tick():
                assert kind=='RESULT',(kind,packet)
                r=result(item,kind,packet,cpu,wall,pid)
                status[r['sample_id']]=r
            assert time.monotonic()-started<=150
    finally:
        pool.close()
    assert len(status)==4 and any(x['reasonable'] for x in status.values())
    write('metrics/reconstruction_smoke.json',status)
    print({k:v['status'] for k,v in status.items()},flush=True)


if __name__=='__main__':
    main()
