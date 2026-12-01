"""P63 common training, held-time snapshots, and per-view trace capture."""
import argparse
from collections import defaultdict
import gzip
import json
import math
import os
from statistics import mean
import time

import numpy as np
import torch

from p63 import H,ARMS,TRAIN_SEEDS,BATCH,GEN_BATCH,MILESTONES,seed,sha,read,write,ckpt
from arch46 import Replica
from data45 import START,START_SHA
from loss62 import complete
from loss63 import objective,effective_diagnostics
from model27 import read_weight,save_weight
from mtp45 import loss as official_loss
from train62 import selected_rows,prepare,validate,sync,verify_cause


def data():
    cfg=read('manifests/input_lock.json')
    return tuple(read(cfg['views'][p]['path']) for p in ('train','val'))


def net_for(arm,sd,device='cuda'):
    if device=='cuda':
        assert os.environ.get('P63_CARD') in ('0','5')
        assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA H20'
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(seed('model',sd))
    m=Replica('M3' if arm=='A6' else 'M1',sd).to(device)
    torch.manual_seed(seed('group dropout',sd))
    return m


def optimizer(net):
    fields=list(net.parameters())
    return torch.optim.AdamW([dict(params=[x for x in fields if x.ndim>1],weight_decay=.1),
                              dict(params=[x for x in fields if x.ndim<=1],weight_decay=0.)],
                              lr=1e-4,betas=(.9,.95),fused=True)


def stopcheck():
    if (H/'STOP').exists():
        raise RuntimeError('P63 stop requested')


def schedule(n,updates,sd):
    rng=np.random.default_rng(seed('frozen shuffle',sd))
    num=n*math.ceil(BATCH*updates/n)
    order=np.concatenate([rng.permutation(n) for _ in range(num//n)])[:BATCH*updates]
    return order.reshape(updates,BATCH)


def check_budget():
    stopcheck()
    if 'P63_STOP_EPOCH' in os.environ:
        if time.time()>float(os.environ['P63_STOP_EPOCH']):
            raise TimeoutError('Stage time limit reached')


def one(m,opt,items,arm,fixed=None,efficient=False):
    check_budget()
    t0=sync()
    x,y,p,s=prepare(selected_rows(items,'A0' if arm in ('A1','A6') else 'A1'),'cuda')
    n=y.ne(-100).sum(-1)
    idx=torch.tensor([fixed[z['group']] for z in items],device='cuda') if arm=='A4' else None
    if efficient:
        assert arm=='A4'
        picked=idx+2*torch.arange(len(items),device='cuda')
        x,y,p,s=x[picked],y[picked],p[picked],s[picked]
    opt.zero_grad(set_to_none=True)
    t1=sync()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        if arm=='A6':
            value,parts=official_loss(m,x,y,p,s,torch.zeros_like(y,dtype=torch.bool))
            ell=None
        else:
            probs=m(x,p,s)
    if arm != "A6":
        ell,_=complete(probs,y)
        if efficient:
            value=ell.sum()/y.ne(-100).sum()
            ell=None
        else:
            ell=ell.reshape(-1,2)
            value=objective(ell,n.reshape(-1,2),arm,idx)
    t2=sync()
    value.backward()
    t3=sync()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    t4=sync()
    measure=dict(loss=float(value.detach()),step_s=t4-t0,forward_s=t2-t1,backward_s=t3-t2,
         optimizer_s=t4-t3,data_s=t1-t0,padded=y.numel(),tokens=int(y.ne(-100).sum()),groups=len(items),
         forward_views=y.shape[0],selected_grad_views=len(items) if arm in ('A3','A4') else y.shape[0])
    if arm=='A6':
        measure.update(next_loss=float(parts[0]),aux_loss=float(parts[1]),
                       aux_tokens=int(y[:,1:].ne(-100).sum()))
    if ell is not None and arm in ('A2','A3','A4','A5'):
        with torch.no_grad():
            _,w,j=effective_diagnostics(ell)
            measure.update(nll=ell.tolist(),weights=w.tolist(),
                           min_choices=j.tolist(),fixed_choices=idx.tolist() if idx is not None else None)
    return measure


def measure_fixed(m,train):
    rows=validate(m,train)
    assert all(r['K']==2 for r in rows)
    z=[]
    for r in rows:
        nll=[s['nll'] for s in r['detail']]
        z.append(dict(group=r['group'],nll=nll,winner=int(nll[1]<nll[0]),
                      tie=nll[0]==nll[1],gap=nll[1]-nll[0]))
    return z


def fixed_table():
    options=read('manifests/fixed_best_train.json')
    return {r['group']:r['winner'] for r in options}


def bench():
    assert sha(START)==START_SHA
    train,val=data()
    clean=net_for('A1',101)
    t0=sync()
    choices=measure_fixed(clean,train)
    fixed_s=sync()-t0
    assert len({r['group'] for r in choices})==1847
    write('manifests/fixed_best_train.json',choices)
    causal=verify_cause(clean,val)
    init=validate(clean,val)
    write('metrics/validation_init.json',init)
    del clean
    fixed=fixed_table()
    specs=[(a,a,False) for a in ARMS[1:]]+[('A4efficient','A4',True)]
    pilot={}
    temp_net=None
    for name,arm,eff in specs:
        model=net_for(arm,101)
        opt=optimizer(model)
        torch.cuda.reset_peak_memory_stats()
        first=next(model.parameters()).detach().clone()
        sched=schedule(len(train),24,101)
        run=[one(model,opt,[train[t] for t in ids],arm,fixed,eff) for ids in sched]
        assert not next(model.parameters()).detach().equal(first)
        assert all(math.isfinite(r['loss']) for r in run)
        if arm=='A5':
            pt=H/'.runtime/smoke_a5_complete.pt'
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'rng':torch.cuda.get_rng_state()},pt)
            checked=torch.load(pt,map_location='cuda',weights_only=True)
            rr=net_for('A5',101)
            rr.load_state_dict(checked['model'],strict=True)
            oo=optimizer(rr)
            oo.load_state_dict(checked['optimizer'])
            assert all(a.detach().equal(b.detach()) for a,b in zip(rr.parameters(),model.parameters(),strict=True))
            assert len(oo.state)==len(opt.state) and checked['rng'].numel()>0
            del rr,oo,checked
            temp_net=H/'.runtime/smoke_a5_complete.pt'
        pilot[name]=dict(mean_step_s=mean(r['step_s'] for r in run[6:]),steps=run,peak=torch.cuda.max_memory_allocated())
        del model,opt
        print('benchmark',name,pilot[name]['mean_step_s'],flush=True)
    probe_state=torch.load(temp_net,map_location='cpu',weights_only=True)
    temp_net=net_for('A5',101).eval()
    temp_net.load_state_dict(probe_state['model'],strict=True)
    del probe_state
    from generate63 import decode_block,roster
    probe=roster(val,20,101,'pilot')
    clocks={}
    for decoder in ('C0','C2'):
        rows,counts=decode_block(temp_net.base,probe,'A5',decoder,'BENCHMARK_WEIGHTS',0)
        clocks[decoder]=counts['wall_complete_s']
        write(f'metrics/generation_bench_{decoder}.json',dict(records=rows,timing=counts))
    write('metrics/benchmark.json',dict(pilot=pilot,causal_max_abs=causal,train_fixed_forward_s=fixed_s,
          generation_20=clocks,fixed_alternative=sum(v['winner'] for v in choices),fixed_ties=sum(v['tie'] for v in choices)))
    print('benchmark PASS',clocks,flush=True)


def gradient(m,items,fixed):
    state=m.training
    m.eval()
    entries=selected_rows(items,'A1')
    x,y,p,s=prepare(entries,'cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=m(x,p,s)
    ell,_=complete(z,y)
    ell=ell.reshape(-1,2)
    length=y.ne(-100).sum(-1).reshape(-1,2)
    chosen=torch.tensor([fixed[r['group']] for r in items],device='cuda')
    named=list(m.named_parameters())
    gp={}
    for a in ('A5','A3','A4','A2'):
        v=objective(ell,length,a,chosen)
        g=torch.autograd.grad(v,[par for _,par in named],retain_graph=a!='A2',allow_unused=True)
        gp[a]=[u.detach().float() if u is not None else None for u in g]
    ans={}
    for a in ('A3','A4','A2'):
        totals=defaultdict(lambda:np.zeros(4))
        for (name,_),a5,cmp in zip(named,gp['A5'],gp[a],strict=True):
            if a5 is None or cmp is None:
                assert a5 is None and cmp is None
                continue
            labels=name.split('.')
            subsystem='.'.join(labels[1:3]) if labels[1].startswith('blocks') else labels[1]
            values=np.array([torch.sum(a5*a5).item(),torch.sum(cmp*cmp).item(),torch.sum(a5*cmp).item(),
                             torch.sum((a5-cmp).square()).item()])
            totals[subsystem]+=values
            totals['all']+=values
        def pack(v):
            x,y,w,d=v
            return dict(eml_norm=math.sqrt(x),other_norm=math.sqrt(y),cosine=float(w/math.sqrt(x*y)) if x*y>0 else None,
                        relative_l2=float(math.sqrt(d/x)) if x>0 else None)
        ans[a]={k:pack(v) for k,v in totals.items()}
    m.train(state)
    return ans


def checkpoint(m,sd,arm,step,val,train,active,mark,fixed,opt=None):
    if step==0 and arm!='A6':
        f=str(START)
        d=START_SHA
        valid=read('metrics/validation_init.json')
    else:
        f=ckpt(sd,arm,step)/'model.pt'
        f.parent.mkdir(parents=True,exist_ok=True)
        save_weight(f,m)
        d=sha(f)
        valid=validate(m,val)
    write(ckpt(sd,arm,step)/'state.json',dict(path=str(f),sha=d,active_s=active,marker=mark,step=step))
    write(ckpt(sd,arm,step)/'validation.json',valid)
    if arm=='A5' and mark:
        spec=read('configs/plan.json')
        ids=spec['gradient_groups']
        train_probe=[train[i] for i in ids]
        training=validate(m,train_probe)
        proof=gradient(m,train_probe[:8],fixed)
        write(ckpt(sd,arm,step)/'mechanism.json',dict(train_probe=training,gradients=proof))
    return ckpt(sd,arm,step)/'state.json'


def train(sd,arm):
    begin=time.monotonic()
    plan=read('configs/plan.json')
    assert sd in plan['seeds'] and arm in ARMS[1:]
    for f,d in plan['hashes'].items():
        assert sha(f)==d,f
    train_rows,val=data()
    batch_tape=np.load(H/f'manifests/steps_{sd}.npy',allow_pickle=False)
    fixed=fixed_table()
    m=net_for(arm,sd)
    opt=optimizer(m)
    torch.cuda.reset_peak_memory_stats()
    path=H/f'logs/train_{sd}_{arm}.jsonl.gz'
    assert not path.exists()
    stats=defaultdict(float)
    equal=None
    brief={}
    manifest={}
    stat_file=checkpoint(m,sd,arm,0,val,train_rows,0.,True,fixed)
    manifest['0']=str(stat_file)
    with gzip.open(path,'wt',compresslevel=1) as log:
        for state,batch in enumerate(batch_tape,1):
            items=[train_rows[i] for i in batch]
            z=one(m,opt,items,arm,fixed)
            assert z['tokens']==2*sum(len(x['A0'])-1 for x in items)
            for k in ('groups','tokens','padded','step_s','forward_s','backward_s','optimizer_s','aux_tokens','forward_views','selected_grad_views'):
                stats[k]+=z.get(k,0)
            log.write(json.dumps(dict(step=state,**z),allow_nan=False)+'\n')
            target=plan['equal_active_s']
            crossing=equal is None and stats['step_s']>=target
            mark=state in MILESTONES
            if mark or crossing:
                active=stats['step_s']
                ff=checkpoint(m,sd,arm,state,val,train_rows,active,mark,fixed)
                manifest[str(state)]=str(ff)
                if crossing:
                    equal=str(ff)
                brief[str(state)]=active
                log.flush()
                print(sd,arm,state,round(active,3),flush=True)
    receipt=dict(seed=sd,arm=arm,physical=int(os.environ['P63_CARD']),counts=stats,wall_s=time.monotonic()-begin,
        saved=manifest,equal=equal,steps=brief,peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),params=sum(x.numel() for x in m.parameters()))
    write(f'metrics/train_{sd}_{arm}.json',receipt)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=('benchmark','train'))
    ap.add_argument('--seed',type=int)
    ap.add_argument('--arm')
    args=ap.parse_args()
    bench() if args.phase=='benchmark' else train(args.seed,args.arm)
