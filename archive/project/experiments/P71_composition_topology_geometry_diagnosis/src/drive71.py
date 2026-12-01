"""Resource-limited P71 scheduler, never signals another user's process."""
import csv
import os
import signal
import subprocess
import sys
import time

from common71 import *

def smi(*args):
    return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True,timeout=15)

def device_snapshot():
    data=[x for x in csv.reader(smi('-i',','.join(CARDS),
          '--query-gpu=index,name,uuid,memory.free,compute_mode').splitlines(),skipinitialspace=True) if x]
    apps=smi('--query-compute-apps=gpu_uuid,pid,used_memory').splitlines()
    busy={x.split(',')[0].strip() for x in apps if x}
    for i,name,uuid,_,_ in data:
        assert name=='NVIDIA H20' and uuid==CARDS[i],data
    assert len(data)==len(CARDS)
    eligible=[i for i,_,u,f,m in data if int(f)>=8192 and (m!='Exclusive_Process' or u not in busy)]
    return dict(devices=data,apps=apps,eligible=eligible,ts=time.time())

class Scheduler:
    def __init__(self):
        self.receipts=[]
        self.live={}
        old=H/'logs/leases.json'
        if old.exists():self.receipts=read(old)
        self.start_time=time.time()
    def charged(self):
        return sum(r['s'] for r in self.receipts)+sum(time.monotonic()-a['timer'] for a in self.live.values())
    def end(self,card):
        q=self.live.pop(card)
        proc=q.pop('process')
        q.update(s=time.monotonic()-q.pop('timer'),pid=proc.pid,rc=proc.wait(),end=time.time())
        self.receipts.append(q)
        write('logs/leases.json',self.receipts)
        print('release',card,q['name'],q['rc'],round(q['s'],2),flush=True)
        return q['rc']
    def abort(self):
        for q in self.live.values():
            t=q['process']
            if t.poll() is None:
                try:os.killpg(t.pid,signal.SIGKILL)
                except ProcessLookupError:pass
        for card in list(self.live):self.end(card)
    def launch(self,card,name,jobs,snap):
        stop()
        rem=CAP-self.charged()
        if rem<60:raise TimeoutError('Insufficient GPU allowance')
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=CARDS[card],P71_CARD=card,P71_DEADLINE=str(time.time()+rem/len(CARDS)-10))
        rel=f'manifests/jobs_{name}_{card}.json'
        write(rel,jobs)
        logfile=H/f'logs/gpu_{name}_{card}.log'
        with logfile.open('x') as log:
            t=time.monotonic()
            proc=subprocess.Popen([sys.executable,str(H/'src/generate71.py'),rel],env=env,cwd=H,
                                  stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        self.live[card]=dict(card=card,uuid=CARDS[card],name=name,start=time.time(),
                             timer=t,process=proc,logging=str(logfile),snapshot=snap)
        print('start',card,name,len(jobs),proc.pid,flush=True)
    def run(self,name,jobs,maximum_devices=None):
        snap=device_snapshot()
        write(f'logs/devices_{name}.json',snap)
        cards=snap['eligible']
        if maximum_devices is not None:cards=cards[:maximum_devices]
        if not cards:raise RuntimeError('No authorized, usable H20 in shared mode')
        # Keep both paired arms on the same device. Sort tasks by run to amortize weight loads.
        jobs=sorted(jobs,key=lambda r:(r['run'],r['id']))
        if name in ('smoke',) and len(jobs)<len(cards):cards=cards[:len(jobs)]
        for k,card in enumerate(cards):
            self.launch(card,name,jobs[k::len(cards)],snap)
        failed=[]
        while self.live:
            stop()
            if CAP-self.charged()<len(self.live)*4:raise TimeoutError('Cumulative GPU time cap')
            for c,q in list(self.live.items()):
                if q['process'].poll() is not None:
                    rc=self.end(c)
                    if rc:failed.append((c,rc))
            if failed:raise RuntimeError(f'P71 GPU child failure {failed}')
            time.sleep(.4)

def main():
    stop()
    b=Scheduler()
    state='STOP'
    message='unexpected'
    try:
        for name in ('input_lock','smoke','development','natural_ceiling','anchored'):
            assert (H/f'manifests/{name}.json').is_file()
        for q in read('manifests/input_lock.json')['sources']:
            assert sha(Path(q['path']))==q['sha256'],q['path']
        b.run('smoke',read('manifests/smoke.json'))
        bench=[read(f)['timing'] for f in (H/'generation').glob('smoke*/*/*.json')]
        assert len(bench)==5 and all(x['physical_steps']==415 for x in bench)
        write('logs/smoke_summary.json',bench)
        b.run('development',read('manifests/development.json'))
        deadline=time.monotonic()+1200
        dev_path=H/'reconstruction/development_coverage.json'
        while not dev_path.exists():
            stop()
            if time.monotonic()>deadline:
                raise TimeoutError('CPU development coverage did not complete; all development evidence retained')
            time.sleep(2)
        coverage=read(dev_path)
        dev=[read(f)['timing'] for f in (H/'generation/development').glob('*/*.json')]
        assert len(dev)==81 and sum(x['requests'] for x in dev)==900
        # Forecast from whole block observed timings, no reading of formal or dev outcomes.
        full=read('manifests/natural_ceiling.json')
        anchor=read('manifests/anchored.json')
        per=max(x['wall_complete_s'] for x in sorted(dev,key=lambda q:q['wall_complete_s'])[:77])
        def forecast(n):
            return 2*(n+len(anchor))*per*1.65+180
        alternatives=[r for r in (1,2,3,4,5) if forecast(r*27)<CAP-b.charged()]
        if not alternatives:raise TimeoutError('Formal paired cohort cannot fit projected budget')
        n=27*(min(alternatives) if coverage['upper_bound_common_ge5']>=30 else max(alternatives))
        expected=sum(len(x['requests']) for x in full[:n])
        write('manifests/formal_freeze.json',dict(n_blocks=n,n_natural_per_arm=expected,
                estimate_gpu_s=forecast(n),development_block_p95_s=per,charged_at_lock_s=b.charged(),
                anchored_per_arm=sum(len(r['requests']) for r in anchor),natural_roster=full[:n],
                anchored_sha=sha('manifests/anchored.json'),development_coverage=coverage,temperature_reference='development only'))
        b.run('formal',anchor+full[:n])
        state='PASS'
        message='Completed smoke, developmental, anchored and natural generation.'
    except BaseException as e:
        message=f'{type(e).__name__}: {e}'
        raise
    finally:
        b.abort()
        write('logs/gpu_end.json',dict(status=state,reason=message,reserved_gpu_s=b.charged(),
                gpu_h=b.charged()/3600,wall_s=time.time()-b.start_time,released=True,
                end=time.time(),cards=sorted({q['card'] for q in b.receipts})))

if __name__=='__main__':main()
