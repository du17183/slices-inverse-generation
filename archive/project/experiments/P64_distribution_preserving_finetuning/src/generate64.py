"""Inference only. Use the frozen P30 sampler with a scoped temperature override."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import sys
import time

import torch

import generate as p16
from generate62 import consume
from event43 import G
from kv import KVDecoder
from sample30 import decode
from weights64 import base,load_spec,state,extract
from model27 import model
from p64 import H,P62,SEEDS,BATCH,TARGET,read,root,seed,sha,write


def roster(count,sd,phase,target=TARGET):
    val=read(P62/'equivalent_views/val.json')
    ordered=sorted(val,key=lambda r:seed('condition',phase,sd,r['group']))[:count//4]
    assert len(ordered)==count//4 and count%BATCH==0
    rows=[]
    for group in ordered:
        for _ in range(4):
            i=len(rows)
            rows.append(dict(candidate_id=i,request_id=f'P64-{phase}-{sd}-{i:04d}',crystal_group=group['group'],
                target_system=group['system'].lower(),condition=dict(formation_energy_per_atom=target),
                block=i//BATCH,sampling_seed=seed('sampler',phase,sd,i//BATCH)%2**32))
    return rows


@contextmanager
def temperature(multiplier):
    old=p16.PLAN['t']
    p16.PLAN['t']=old*multiplier
    try:
        yield
    finally:
        p16.PLAN['t']=old


@torch.inference_mode()
def block(m,rows,arm,decoder,digest,temp):
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    t=time.monotonic()
    start.record()
    with temperature(temp):
        words,traces,clocks=decode(KVDecoder(m),G,rows,rows[0]['sampling_seed'],decoder)
    end.record()
    end.synchronize()
    clocks.update(device_span_s=start.elapsed_time(end)/1000,wall_complete_s=time.monotonic()-t,
         physical=os.environ['P64_CARD'],actual_consumed_tokens=sum((x.index(G.stoi['<'])+1) if G.stoi['<'] in x else len(x) for x in words))
    result=[consume(r,arm,decoder,x,y,digest) for r,x,y in zip(rows,words,traces,strict=True)]
    return dict(records=result,timing=clocks)


def setup():
    assert os.environ['P64_CARD'] in ('0','5') and torch.cuda.device_count()==1
    assert torch.cuda.get_device_name(0)=='NVIDIA H20'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def stopcheck():
    if (H/'STOP_ALL').exists():
        raise RuntimeError('P64 stop requested')
    if time.time()>float(os.environ['P64_STOP_EPOCH']):
        raise TimeoutError('Per-stage resource lease expired')


def spec(sd,arm,step,ac=1.,ab=1.):
    return dict(seed=sd,arm=arm,step=step,coeff=dict(property=ac,sequence=ab),
        checkpoint=state(sd,arm,step))


@torch.inference_mode()
def benchmark():
    setup()
    from train62 import prepare,selected_rows
    from arch46 import Replica
    from model27 import read_weight
    from weights64 import merge
    a=base()
    val=read(P62/'equivalent_views/val.json')
    x,y,p,s=prepare(selected_rows(val[:2],'A0'),'cuda')
    original=model().cuda().eval()
    original.load_state_dict(a,strict=True)
    orig=original(x,prop=p,sym=s)[0]
    del original
    checks={}
    for sd in SEEDS:
        for arm in ('A1','A6'):
            stopcheck()
            hi=spec(sd,arm,2000)
            lo=spec(sd,arm,2000,0.,0.)
            f=Replica('M3' if arm=='A6' else 'M1',sd)
            f.load_state_dict(read_weight(hi['checkpoint']['path']),strict=True)
            f=f.cuda().eval()
            h=f(x,p,s)
            del f
            r={}
            for label,want,q in [('0',orig,lo),('1',h,hi)]:
                net=load_spec(a,q).cuda()
                z=net(x,prop=p,sym=s)[0]
                r[label]=dict(max_abs=(z-want).abs().max().item(),exact=torch.equal(z,want))
                assert r[label]['exact'],r
                del net
            checks[f'{sd}:{arm}']=r
    fused=load_spec(a,spec(101,'A1',2000,.5,.5)).cuda()
    rows=roster(20,101,'benchmark')
    times={}
    for k in ('C0','C2'):
        out=block(fused,rows,'BENCH',k,'BENCHMARK',1.)
        times[k]=out['timing']['wall_complete_s']
        write(f'metrics/bench_{k}.json',out)
    write('metrics/benchmark.json',dict(checks=checks,timing_s=times,temperature=p16.PLAN['t'],
          top_k=p16.PLAN['k'],top_p=p16.PLAN['p'],peak=torch.cuda.max_memory_allocated()))
    print('P64 endpoint logits exact',len(checks),'timing',times,flush=True)


def queue(stage):
    setup()
    lock=read(f'manifests/{stage}_jobs.json')
    a=base()
    for key,j in lock.items():
        stopcheck()
        d=root(j['panel'])
        out=d/f"generation_{j['label']}.json"
        with (H/f'.runtime/{stage}_{key}.claim').open('a') as f:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if out.exists():
                continue
            assert sha(j['requests'])==j['request_sha']
            rows=read(j['requests'])
            m=load_spec(a,j['spec']).cuda().eval()
            digest=j['identity']
            t=time.monotonic()
            for dec in j['decoders']:
                q=d/f"generation/{j['label']}/{dec}"
                q.mkdir(parents=True,exist_ok=True)
                for n,b in enumerate(range(0,len(rows),BATCH)):
                    stopcheck()
                    path=q/f'block_{n:03d}.json'
                    if path.exists():
                        original=read(path)['records']
                        assert [v['request_id'] for v in original]==[v['request_id'] for v in rows[b:b+BATCH]]
                        assert all(v['checkpoint_sha']==digest for v in original)
                        continue
                    outv=block(m,rows[b:b+BATCH],j['label'],dec,digest,j['temperature'])
                    write(path,outv)
            del m
            write(out,dict(key=key,identity=digest,wall_s=time.monotonic()-t,physical=os.environ['P64_CARD']))
            print(stage,key,len(rows),round(time.monotonic()-t,2),flush=True)
    torch.cuda.empty_cache()


if __name__=='__main__':
    benchmark() if sys.argv[1]=='benchmark' else queue(sys.argv[1])
