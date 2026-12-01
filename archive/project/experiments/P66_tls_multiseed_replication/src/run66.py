"""Execute the authorized GPU phases with shared-device leases and a hard total."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time

from p66 import *

class Budget:
    def __init__(self):
        self.lock=threading.Lock()
        self.done=[]
        p=H/'metrics/gpu_leases.json'
        if p.exists():
            self.done=read(p)
        self.active={}
        self.failed=False

    def total(self,now):
        return sum(x['gpu_s'] for x in self.done)+sum(now-x for x in self.active.values())

    def run(self,card,mode,sd,arm=None,limit=None):
        gate()
        key='-'.join(map(str,[mode,sd,*([arm] if arm else []),card]))
        with self.lock:
            if self.failed: raise RuntimeError('A sibling GPU job failed')
            assert card not in self.active
            mem=subprocess.check_output(['nvidia-smi','-i',card,
                 '--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
            assert mem[0]==CARDS[card] and int(mem[1])>=7000,(card,mem)
            now=time.monotonic()
            remaining=MAX_GPU_S-self.total(now)
            if remaining<=0:raise TimeoutError('GPU cumulative lease exhausted')
            self.active[card]=now
            signed=min(limit or remaining,remaining)
        end=time.time()+signed
        enc=os.environ|{'P66_CARD':card,'CUDA_VISIBLE_DEVICES':CARDS[card],'P66_GPU_DEADLINE':str(end)}
        extra=[arm] if arm else []
        log=H/f'logs/job_{key}.log'
        err='none';done=False
        proc=None;code=None
        try:
            with log.open('x',buffering=1) as fp:
                proc=subprocess.Popen([sys.executable,'-u',str(H/'src/gpu66.py'),mode,str(sd),*extra],
                                      env=enc,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
                while proc.poll() is None:
                    with self.lock:
                        expired=self.total(time.monotonic())>=MAX_GPU_S-3
                    if expired or time.time()>=end or (H/'STOP_ALL').exists():
                        err='lease expired or manual stop'
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(2)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                        break
                    time.sleep(.2)
                code=proc.returncode
                done=code==0 and err=='none'
                if not done:raise RuntimeError(f'{key} status={code} {err}, see {log}')
        except BaseException as exc:
            err=repr(exc)
            with self.lock: self.failed=True
            raise
        finally:
            with self.lock:
                start=self.active.pop(card)
                r=dict(task=key,mode=mode,seed=sd,arm=arm,card=card,uuid=CARDS[card],gpu_s=time.monotonic()-start,
                       status='PASS' if done else 'FAILED',exit=code,reason=err,log=str(log),free_mib_at_launch=int(mem[1]))
                self.done.append(r);write('metrics/gpu_leases.json',self.done)

def parallel(budget,lines,mode):
    def task(card,items):
        for sd,arm in items:
            budget.run(card,mode,sd,arm,limit=210 if mode=='benchmark' else None)
    with ThreadPoolExecutor(max_workers=len(lines)) as p:
        jobs=[p.submit(task,c,q) for c,q in lines.items()]
        for j in jobs:j.result()

def map_queues(external=()):
    pairs={}
    for card,seeds in [('0',(201,203)),('5',(202,))]:
        pairs[card]=[(sd,arm) for arm in ('A2','A3','A0','A1',*external) for sd in seeds]
    return pairs

def predict(budget):
    bench={c:read(f'metrics/benchmark_gpu{c}.json') for c in CARDS}
    per_step=max(statistics.mean(i['step_s'] for i in steps[6:]) for v in bench.values() for steps in v['steps'].values())
    block=max(i['wall_complete_s'] for v in bench.values() for i in v['gen'])
    base=max(v['validation_batch_s'] for v in bench.values())
    fixed_time=18.+6.*(60*base+4)
    def est(n,n_ext):return budget.total(time.monotonic())+1.3*(12*(per_step*2000+fixed_time)+(24+n_ext)*(n/20)*block+n_ext*12)
    sizes={str(n):{str(ext):est(n,ext) for ext in (0,6,12)} for n in (300,500)}
    n=500 if est(500,0)<=MAX_GPU_S else 300
    if est(n,0)>MAX_GPU_S:raise RuntimeError(f'Bench predicted budget insufficient for complete four arms: {sizes}')
    external=['F','T12','K2','W3'] if est(n,12)<=MAX_GPU_S else ['T12','K2'] if est(n,6)<=MAX_GPU_S else []
    result=dict(n=n,external=external,per_step_s=per_step,block_s=block,validation_batch_s=base,
               estimates_gpu_s=sizes,maximum_gpu_s=MAX_GPU_S,prereg_sha=sha(H/'reports/P66_preregistered_analysis.md'))
    write('manifests/benchmark_budget_decision.json',result)
    return result

def formal(plan):
    old=read(P62/'manifests/generation_lock.json')['weights']
    lock=read('manifests/input_lock.json')
    weights={}
    for sd in SEEDS:
        for a in ARMS:
            z=read(f'metrics/train_{sd}_{a}.json')
            assert z['updates']==2000
            ck=z['milestones']['2000']
            assert z['batch_sha']==lock['seed'][str(sd)]['batch_sha']
            weights[f'{sd}:{a}']=dict(path=ck['checkpoint'],sha=ck['sha'],decoders=list(DECS),t=.9)
        for a in plan['external']:
            v=(dict(path=lock['init'],sha=lock['init_sha']) if a in ('F','T12') else {k:old[a][k] for k in ('path','sha')})
            assert sha(v['path'])==v['sha']
            weights[f'{sd}:{a}']=dict(**v,decoders=['C2'],t=1.08 if a=='T12' else .90)
    n=plan['n']
    rec=dict(n=n,weights=weights,requests={str(s):sha(H/f'manifests/requests_{s}_{n}.json') for s in SEEDS},
        total=n*sum(len(x['decoders']) for x in weights.values()),cpu_workers=36,task_timeout_s=90)
    write('manifests/formal_execution.json',rec)

def main():
    host();lock=read('manifests/input_lock.json')
    for p,d in lock['local_files'].items():assert sha(H/p)==d,p
    for p,d in lock['sources'].items():assert sha(p)==d,p
    receipt=H/'metrics/gpu_driver_status.json'
    budget=Budget()
    try:
        if sys.argv[1:]==['resume-generation']:
            plan=read('manifests/benchmark_budget_decision.json')
            assert plan['prereg_sha']==sha(H/'reports/P66_preregistered_analysis.md')
            assert len(list((H/'metrics').glob('train_*.json')))==12
            assert not (H/'manifests/formal_execution.json').exists()
            assert not any((H/'generation').rglob('block_*.json'))
            print('P66 generation-only continuation from twelve closed training receipts',flush=True)
        elif not sys.argv[1:]:
            parallel(budget,{'0':[(201,None)],'5':[(202,None)]},'benchmark')
            plan=predict(budget)
            print('P66 capacity and selected evaluation volume:',plan,flush=True)
            parallel(budget,map_queues(),'train')
        else:
            raise ValueError('Unknown P66 driver arguments')
        formal(plan)
        print('P66 training complete, generation manifest sealed',flush=True)
        parallel(budget,map_queues(plan['external']),'generate')
    except BaseException as exc:
        write(receipt,dict(status='FAILED',reason=repr(exc),gpu_s=budget.total(time.monotonic())))
        raise
    write(receipt,dict(status='PASS',gpu_s=budget.total(time.monotonic())))

if __name__=='__main__':main()
