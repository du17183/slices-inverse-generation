"""Monitor this run's owned GPU children and seal the formal request matrix."""
import argparse
import signal
import subprocess
import sys
import numpy as np

from p68 import *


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
    def start(self,card,stage,arm=None):
        assert card in CARDS and card not in self.jobs
        host()
        visible={x[0]:x for x in csv.reader(nvml().splitlines(),skipinitialspace=True)}
        _,name,uuid,free,mode=visible[card]
        assert uuid==CARDS[card] and int(free)>=15360,(card,visible[card])
        apps=command('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits')
        if mode.strip()=='Exclusive_Process':
            assert not any(line.startswith(uuid+',') for line in apps.splitlines()),(card,mode)
        env=os.environ.copy()
        rem=LIMIT_GPU-self.charged()
        assert rem>30.
        env.update(CUDA_VISIBLE_DEVICES=uuid,P68_CARD=card,P68_GPU_DEADLINE=str(time.time()+rem-5))
        name='_'.join((stage,arm)) if arm else stage
        log=(H/f'logs/{name}.log').open('x')
        argv=[sys.executable,str(H/'src/gpu68.py'),stage]+([arm] if arm else [])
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
                raise TimeoutError('P68 cumulative cap')
            for card,j in list(self.jobs.items()):
                if j['proc'].poll() is not None and self.finish(card)!=0:
                    raise RuntimeError(f'P68 GPU child failed. Examine {j["log"]}.')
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


def benchmark_budget(b):
    raw=read('metrics/benchmark.json')
    times={arm:float(np.mean([r['active_s'] for r in q[6:]])) for arm,q in raw['steps'].items()}
    cycle=max(q['wall_complete_s'] for q in raw['gen'])
    # Include full validation, extra per-sample interpolation and setup cushion.
    def projection(cc, c0):
        blocks=6*(int(np.ceil(cc/GBATCH))+int(np.ceil(c0/GBATCH)))+int(np.ceil(cc/GBATCH))+70
        return (sum(times.values())*2000+blocks*cycle)*1.65+600
    big=projection(500,300)
    small=projection(300,200)
    rem=LIMIT_GPU-b.charged()
    n=(500,300) if big<=rem else ((300,200) if small<=rem else None)
    assert n is not None,(rem,big,small)
    write('manifests/hardware_budget.json',dict(observed_training_step_active_s=times,decode_block_wall_s=cycle,
          estimate_full_gpu_s=big,estimate_reduced_gpu_s=small,remaining_gpu_s=rem,
          equal_active_seconds=min(times.values())*.85*2000,n_C2=n[0],n_C0=n[1],smoke=32,
          selection='before formal outputs'))
    return n


def seal(n):
    cfg=read('manifests/input_lock.json')
    weights=cfg['weights'].copy()
    for arm,i in zip(TRAIN,range(1,4)):
        r=read(f'metrics/train_{arm}.json')
        assert r['steps']==2000 and r['init_sha']==cfg['init_sha'] and r['batch_sha']==cfg['batch_sha']
        kind='original' if arm=='A1' else 'latent'
        weights[arm]=dict(r['milestones']['2000'],kind=kind)
        if r['equal']: weights[f'EQ{i}']=dict(r['equal'],kind=kind)
    cells=[]
    def add(arm,dec,roster,count,mode=None,weights=None):
        cells.append(dict(arm=arm,decoder=dec,roster=roster,n=count,mode=mode,
                          temperature=1.08 if arm=='A5' else .9,weights=weights or arm))
    for arm in (*ARMS,'W3'):
        for i,dec in enumerate(('C2','C0') if arm!='W3' else ('C2',)):
            add(arm,dec,'common',n[i],{'A2':'deterministic','A3':'prior_draw'}.get(arm))
    for arm,mode in [('EQ1',None),('EQ2','deterministic'),('EQ3','prior_draw')]:
        if arm in weights:add(arm,'C2','common',100,mode)
    for mode in ('prior_mean','zero','shuffled','fixed','repeated'):
        add(mode,'C2','common',100,mode,'A3')
    for mode in ('aligned_prior','posterior_draw','interpolation','condition_low','condition_high'):
        src='posterior' if mode in ('aligned_prior','posterior_draw') else mode
        add(mode,'C2',src,20 if mode=='interpolation' else 40,mode,'A3')
    info=dict(n_C2=n[0],n_C0=n[1],cpu_workers=36,timeout=90,weights=weights,cells=cells,
              total=sum(x['n'] for x in cells),rosters=cfg['rosters'])
    write('manifests/formal_execution.json',info)
    print('P68 request lock sealed',n,info['total'],flush=True)
    return weights


def main():
    assert not (H/'metrics/gpu_driver_status.json').exists()
    b=Budget()
    status='STOP'
    detail='failure'
    try:
        b.preflight()
        b.start('3','benchmark'); b.wait()
        n=benchmark_budget(b)
        for card,arm in zip(('0','1','2'),TRAIN): b.start(card,'train',arm)
        b.wait()
        w=seal(n)
        b.wait({'0':['A1','A5']+(['EQ1'] if 'EQ1' in w else []),
                '1':['A2','A4']+(['EQ2'] if 'EQ2' in w else []),
                '2':['A3']+(['EQ3'] if 'EQ3' in w else []),'3':['A0','W3']})
        status='PASS';detail='completed'
    except BaseException as e:
        detail=f'{type(e).__name__}: {e}'
        raise
    finally:
        b.stop()
        write('metrics/gpu_driver_status.json',dict(status=status,detail=detail,
                leases=b.used,total_gpu_s=b.charged(),gpu_h=b.charged()/3600,
                elapsed_wall_s=time.time()-b.cpu_start))


if __name__=='__main__':
    main()
