"""Frozen C2/C0 inference, audited likelihood readout, and grouped beam control."""
import argparse
from contextlib import contextmanager
import numpy as np
import torch
from torch.nn import functional as F
from p69 import *
from model27 import model,read_weight
from arch46 import Replica
from event43 import G,BOS,EOS,WINDOW
from kv import KVDecoder
import generate as p16
from sample30 import decode
from generate62 import consume
from dbs69 import decode_beams
from partial69 import legality
from mask30 import Masks


def setup():
    card=gate()
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA H20'
    assert (p16.PLAN['t'],p16.PLAN['p'],p16.PLAN['k'])==(.9,.9,50)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    return card


def load(w):
    path=Path(w['path'])
    assert sha(path)==w['sha']
    params=read_weight(path)
    if w['model']=='mtp':
        m=Replica('M3',42)
        m.load_state_dict(params,strict=True)
        return m.base.cuda().eval()
    m=model()
    m.load_state_dict(params.get('model_state_dict',params),strict=True)
    return m.cuda().eval()


class LikelihoodReadout:
    def __init__(self,model,policy=None):
        self.cache=KVDecoder(model)
        self.device_rows=[]
        self.policy=policy

    def __call__(self,x,prop,sym):
        out=self.cache(x,prop,sym)
        z=out[0]
        lp=F.log_softmax(z[:,0],dim=1)
        self.device_rows.append(lp)
        if self.policy is not None:
            out=(self.policy(x,z,lp),*out[1:])
        return out

    def logp(self,ids):
        l=torch.stack(self.device_rows).transpose(0,1)
        ids=torch.tensor(ids,device=l.device)
        true=l.gather(2,ids[:,:,None]).squeeze(-1)
        return true.tolist()


@contextmanager
def temp(t):
    old=p16.PLAN['t'];p16.PLAN['t']=t
    try:yield
    finally:p16.PLAN['t']=old


def replay(row,cache):
    if row['readout_status']!='OK' or not row['c2_replay_pass']:return None
    # This replay checks reference and fast masks on every observed token.
    masks=[]
    ids=[BOS,*row['token_ids'][:row['first_eos']+1]]
    for _,_,legal in legality(ids,cache):
        if legal is None:
            masks.append(None)
        else:
            m=0
            for k in legal:m|=1<<k
            masks.append(hex(m))
    return masks


@torch.inference_mode()
def block(m,r,arm,dec,weight,temperature,beams=None,policy=None):
    gate()
    start=time.monotonic()
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
    a.record()
    extras=None
    if beams is not None:
        extras,timing=decode_beams(m,r,temperature,**beams)
        ids=[q['seq'] for q in extras]
        traces=[{'dead_step':q['dead_step']} for q in extras]
        probs=None
    else:
        obs=LikelihoodReadout(m,policy)
        with temp(temperature):
            ids,traces,timing=decode(obs,G,r,r[0]['sampling_seed'],dec)
        probs=obs.logp(ids)
    b.record();b.synchronize()
    records=[]
    cache=Masks(G)
    for j,(request,seq,trace) in enumerate(zip(r,ids,traces,strict=True)):
        result=consume(request,arm,dec,seq,trace,weight)
        n=result['first_eos']+1 if result['first_eos'] is not None else WINDOW
        ll=sum(probs[j][:n]) if probs is not None else extras[j]['raw_nll']
        meta=dict(log_probability=ll,average_log_probability=ll/n,generated_to_first_eos=n,
                  likelihood_scope='raw full-vocabulary conditional')
        if dec=='C2':meta['valid_masks_hex']=replay(result,cache)
        if extras is not None:
            q=extras[j]
            meta.update(all_beam_tokens=q['all_beam_tokens'],all_beam_quality=q['all_beam_quality'],
                        group=q['group'],chosen=q['chosen'],active_beams=q['active_beams'])
        if policy is not None:
            meta['online_event_receipt']=policy.receipt(j)
        records.append(result|meta)
    timing.update(device_span_s=a.elapsed_time(b)/1000,wall_complete_s=time.monotonic()-start,
                  card=os.environ['P69_CARD'],raw_visible_tokens=sum(z['generated_to_first_eos'] for z in records))
    return dict(records=records,timing=timing)


def benchmark():
    setup()
    cfg=read('manifests/input_lock.json')
    m=load(cfg['weights']['Frozen'])
    v=read('manifests/smoke.json')
    out=[]
    for j,(rows_,t,beam) in enumerate([(v[:20],1.08,None),
                       (v[20:],1.08,dict(groups=2,width=2,strength=.5))]):
        got=block(m,rows_,'SMOKE','C2',cfg['weights']['Frozen']['sha'],t,beam)
        assert all(r['c2_replay_pass'] and r['valid_masks_hex'] is not None for r in got['records'])
        write(f'generation/SMOKE/C2/block_{j:03}.json',got)
        out.append(got['timing'])
    write('metrics/benchmark.json',dict(timing=out,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
    print('GPU benchmark smoke passed',out,flush=True)


def run(case_name):
    setup()
    plan=read('manifests/formal_execution.json')
    cell=next(c for c in plan['cells'] if c['key']==case_name)
    cfg=read('manifests/input_lock.json')
    assert sha(H/'manifests'/cell['roster'])==cfg['rosters'][cell['roster']]
    spec=cfg['weights'][cell['weights']]
    model_=load(spec)
    arm,dec=cell['arm'],cell['decoder']
    roster=read('manifests/'+cell['roster'])
    groups={}
    for x in roster:groups.setdefault(x['block'],[]).append(x)
    history=None
    if cell.get('online'):
        from online69 import AcceptedHistory
        history=AcceptedHistory(cell)
    t0=time.monotonic()
    for b,rr in sorted(groups.items()):
        gate()
        policy=history.policy(rr,cell['temperature']) if history else None
        got=block(model_,rr,arm,dec,spec['sha'],cell['temperature'],cell.get('beams'),policy)
        write(f'generation/{arm}/{dec}/block_{b:03}.json',got)
        if history:
            history.accept_group(rr)
        if b%10==0: print(arm,dec,b,len(groups),flush=True)
    write(f"metrics/generation_{case_name}.json",dict(arm=arm,dec=dec,elapsed_s=time.monotonic()-t0,
             n=len(roster),card=os.environ['P69_CARD'],peak_reserved=torch.cuda.max_memory_reserved(),
             peak_allocated=torch.cuda.max_memory_allocated()))
    print('generation complete',case_name,len(roster),time.monotonic()-t0,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=('benchmark','generate'))
    a.add_argument('case',nargs='?')
    q=a.parse_args()
    if q.stage=='benchmark':benchmark()
    else:run(q.case)
