"""Monitor this run's owned GPU children and seal the formal request matrix."""
import argparse
import signal
import subprocess
import sys
import numpy as np

from p69 import *


def command(*args):
    return subprocess.run(args,check=True,text=True,capture_output=True,timeout=20).stdout


def nvml():
    return command('nvidia-smi','-i',','.join(CARDS),'--query-gpu=index,name,uuid,memory.free,compute_mode',
                   '--format=csv,noheader,nounits')


class Budget:
    def __init__(self):
        self.cpu_start=time.time()
        self.jobs={}
        self.used=[]
    def preflight(self):
        host()
        csv_data=nvml()
        rows_={x[0]:x for x in csv.reader(csv_data.splitlines(),skipinitialspace=True)}
        assert set(rows_)==set(CARDS)
        for card,(_,name,uuid,free,mode) in rows_.items():
            assert uuid==CARDS[card] and name=='NVIDIA H20',rows_
        full=[('devices',('nvidia-smi','-L')),('processes',('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits')),
              ('pmon',('nvidia-smi','pmon','-c','1','-i',','.join(CARDS))),('cpu',('lscpu',)),
              ('memory',('free','-h')),('disk',('df','-h',str(H)))]
        data={k:command(*args) for k,args in full}
        write('logs/preflight.json',dict(gpus=rows_,time=time.time(),host=socket.gethostname(),**data))
    def charged(self,now=None):
        now=time.monotonic() if now is None else now
        return sum(a['reserved_s'] for a in self.used)+sum(now-j['timer'] for j in self.jobs.values())
    def available(self):
        raw={x[0]:x for x in csv.reader(nvml().splitlines(),skipinitialspace=True)}
        apps=command('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits')
        busy={z[0] for z in csv.reader(apps.splitlines(),skipinitialspace=True) if z}
        return [card for card in CARDS if card not in self.jobs and int(raw[card][3])>=8192
                and (raw[card][4].strip()!='Exclusive_Process' or CARDS[card] not in busy)]
    def run_flexible(self,queue):
        while queue or self.jobs:
            host()
            if self.charged()+max(len(self.jobs)*2,4)>=LIMIT_GPU:
                raise TimeoutError('P69 cumulative cap')
            for card,j in list(self.jobs.items()):
                if j['proc'].poll() is not None and self.finish(card)!=0:
                    raise RuntimeError(f'P69 GPU child failed. Examine {j["log"]}.')
            if queue:
                usable=self.available()
                if not usable and not self.jobs:raise RuntimeError('No eligible authorized H20 at dispatch')
                for card in usable:
                    if queue:self.start(card,'generate',queue.pop(0))
            time.sleep(.55)
    def start(self,card,stage,arm=None):
        assert card in CARDS and card not in self.jobs
        host()
        visible={x[0]:x for x in csv.reader(nvml().splitlines(),skipinitialspace=True)}
        _,name,uuid,free,mode=visible[card]
        assert uuid==CARDS[card] and int(free)>=8192,(card,visible[card])
        apps=command('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits')
        if mode.strip()=='Exclusive_Process':
            assert not any(line.startswith(uuid+',') for line in apps.splitlines()),(card,mode)
        env=os.environ.copy()
        rem=LIMIT_GPU-self.charged()
        assert rem>30.
        env.update(CUDA_VISIBLE_DEVICES=uuid,P69_CARD=card,P69_GPU_DEADLINE=str(time.time()+rem-5))
        name='_'.join((stage,arm)) if arm else stage
        log=(H/f'logs/{name}.log').open('x')
        argv=[sys.executable,str(H/'src/gpu69.py'),stage]+([arm] if arm else [])
        t=time.monotonic()
        proc=subprocess.Popen(argv,cwd=H,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        log.close()
        self.jobs[card]=dict(proc=proc,timer=t,card=card,uuid=uuid,stage=stage,arm=arm,utc_s=time.time(),
                 log=f'logs/{name}.log',applications_at_launch=apps.splitlines(),prelaunch_memory_mib=int(free))
        print('GPU start',card,stage,arm,proc.pid,flush=True)
    def finish(self,card):
        data=self.jobs.pop(card); proc=data.pop('proc')
        data.update(reserved_s=time.monotonic()-data.pop('timer'),rc=proc.returncode,pid=proc.pid,ended_at=time.time())
        self.used.append(data)
        write('metrics/gpu_leases.json',self.used)
        print('GPU end',card,data['stage'],data['arm'],data['rc'],round(data['reserved_s'],1),flush=True)
        return data['rc']
    def wait(self,queue=None):
        while self.jobs or (queue and any(queue.values())):
            host()
            if self.charged()+max(len(self.jobs)*2,4)>=LIMIT_GPU:
                raise TimeoutError('P69 cumulative cap')
            for card,j in list(self.jobs.items()):
                if j['proc'].poll() is not None and self.finish(card)!=0:
                    raise RuntimeError(f'P69 GPU child failed. Examine {j["log"]}.')
            if queue:
                for card,arms in queue.items():
                    if card not in self.jobs and arms:
                        self.start(card,'generate',arms.pop(0))
            time.sleep(.40)
    def stop(self):
        for j in self.jobs.values():
            if j['proc'].poll() is None:
                try: os.killpg(j['proc'].pid,signal.SIGKILL)
                except ProcessLookupError: pass
        for card,j in list(self.jobs.items()):
            j['proc'].wait(timeout=10)
            self.finish(card)


def seal(b):
    smoke=read('metrics/benchmark.json')['timing']
    stochastic_s=smoke[0]['wall_complete_s']
    beam_s=smoke[1]['wall_complete_s']
    def projected(n):
        # 4 draw streams + A0 C0/C2, T1.08 C0 and K2, with pilot cushions.
        return (8*(n/20)*stochastic_s+(n/12)*beam_s+18*stochastic_s)*1.70+120
    remaining=LIMIT_GPU-b.charged()
    total=500 if projected(500)<remaining else 300 if projected(300)<remaining else None
    if total is None: raise TimeoutError('Insufficient benchmarked budget')
    cells=[]
    def r(arm,dec,roster,temp,model='Frozen',beams=None):
        item=dict(key=arm+'_'+dec,arm=arm,decoder=dec,roster=roster,
                  temperature=temp,weights=model,n=len(read('manifests/'+roster)))
        if beams:item['beams']=beams
        cells.append(item)
    pool=f'test_{total}_pool.json'
    single=f'test_{total}_single.json'
    r('POOL','C2',pool,1.08)
    r('DEV','C2','development.json',1.08)
    r('A0','C2',single,.9)
    r('A0','C0',single,.9)
    r('A1','C0',single,1.08)
    r('K2','C2',single,.9,'K2')
    r('DBS','C2',single,1.08,beams=dict(groups=2,width=2,strength=.5))
    g=read('metrics/mechanism_gate.json')
    write('manifests/formal_execution.json',dict(cells=cells,stage='pool_and_controls',slots=total,
                 total=sum(c['n'] for c in cells),cpu_workers=36,timeout=90,
                 online_gate=g['status'],benchmark_forecast_gpu_s=projected(total),budget_gpu_s=7200))
    return cells


def main():
    assert not (H/'metrics/gpu_driver_status.json').exists()
    b=Budget()
    status='STOP'
    detail='failure'
    try:
        b.preflight()
        eligible=b.available()
        if not eligible:raise RuntimeError('No eligible authorized H20 for smoke')
        b.start(eligible[-1],'benchmark')
        b.wait()
        seal(b)
        b.run_flexible(['POOL_C2','DBS_C2','A0_C2','K2_C2','A0_C0','A1_C0','DEV_C2'])
        status='PASS'
        detail='pool, original C0/C2, strong temperature, GPU DBS and external K2 controls completed'
    except BaseException as e:
        detail=f'{type(e).__name__}: {e}'
        raise
    finally:
        b.stop()
        write('metrics/gpu_driver_status.json',dict(status=status,detail=detail,leases=b.used,total_gpu_s=b.charged(),
                 gpu_h=b.charged()/3600,elapsed_wall_s=time.time()-b.cpu_start))


if __name__=='__main__':main()
