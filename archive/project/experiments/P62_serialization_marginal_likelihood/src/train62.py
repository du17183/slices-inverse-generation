"""Train matched batches using the original MatterGPT and six fixed policies."""
import argparse
import math
import os
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from torch.nn import functional as F

from common62 import H,ARMS,SEED,read,write,sha,sid
from data45 import START,START_SHA,EOS,SYSTEMS
from arch46 import Replica
from loss62 import batch_objective,complete,marginal
from model27 import save_weight
from serialize62 import read_events

BATCH=16


def selected_rows(items,arm,recode=False):
    out=[]
    for row in items:
        primary='A1' if arm in ('B2','B3') else arm
        strings=[row['A0'],row['A1']] if primary=='A1' else [row[primary]]*2
        for ids in strings:
            roles=None
            if recode:
                roles=[]
                distance={}
                events=read_events(ids)
                nodes={e[5][0]:e[2] for e in events if e[1]=='NODE'}
                for e in events:
                    if e[1]=='EDGE':
                        roles.extend([2,3,4])
                        for j in (0,1):
                            distance[e[2]+j-1]=e[2]+j-nodes[e[5][j]]
                    else:
                        roles.append({'HEADER':0,'NODE':1,'EOS':5}[e[1]])
            out.append((ids,row['energy'],SYSTEMS.index(row['system']),roles,distance if recode else None))
    return out


def prepare(entries, device):
    size=max(len(r[0])-1 for r in entries)
    xs,ys,properties,systems=[],[],[],[]
    for ids,energy,system,*_ in entries:
        k=size-(len(ids)-1)
        xs.append(ids[:-1]+[EOS]*k)
        ys.append(ids[1:]+[-100]*k)
        properties.append([energy])
        systems.append(system)
    cfg=[torch.tensor(v,device=device) for v in (xs,ys,properties)]
    symbols=F.one_hot(torch.tensor(systems,device=device),7).float()
    return (*cfg,symbols)


def sync():
    torch.cuda.synchronize()
    return time.monotonic()


def initialize():
    assert os.environ.get('P62_CARD') in ('0','5')
    assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-')
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA H20'
    assert sha(START)==START_SHA
    torch.manual_seed(sid('training',SEED))
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    net=Replica('M1',SEED).cuda()
    matrix=[p for p in net.parameters() if p.ndim>1]
    rest=[p for p in net.parameters() if p.ndim<=1]
    opt=torch.optim.AdamW([{'params':matrix,'weight_decay':.1},{'params':rest,'weight_decay':0.}],
            lr=1e-4,betas=(.9,.95),fused=True)
    torch.cuda.reset_peak_memory_stats()
    return net,opt


def stopcheck():
    if (H/'STOP').exists():
        raise RuntimeError("P62 user stop requested")


def schedule(n,updates):
    r=np.random.default_rng(sid('training groups',SEED))
    total=BATCH*updates
    return np.concatenate([r.permutation(n) for _ in range(math.ceil(total/n))])[:total].reshape(updates,BATCH)


def step(net,opt,items,arm,tau_by_arm):
    stopcheck()
    st=sync()
    material=selected_rows(items,arm)
    inputs,y,props,systems=prepare(material,'cuda')
    lengths=y.ne(-100).sum(-1).reshape(-1,2)
    distinct=torch.tensor([r['K']==2 and arm in ('A1','B2','B3') for r in items],device='cuda')
    tau=tau_by_arm.get(arm)
    opt.zero_grad(set_to_none=True)
    dat=sync()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=net(inputs,props,systems)
    ell,_=complete(logits,y)
    ell=ell.reshape(-1,2)
    loss=batch_objective(ell,lengths,distinct,tau)
    fwd=sync()
    loss.backward()
    back=sync()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    done=sync()
    with torch.no_grad():
        _,w=marginal(ell,distinct,tau)
        weight=w[distinct]
        collapse=dict(strong=int((weight.amax(-1)>.95).sum()),n=len(weight)) if len(weight) else dict(strong=0,n=0)
        if len(weight):
            collapse.update(ess=float(weight.square().sum(-1).reciprocal().mean()),
                            entropy=float(-torch.special.xlogy(weight,weight).sum(-1).mean()),
                            max_weight=float(weight.amax(-1).mean()))
    return dict(loss=float(loss.detach()),norm=float(norm),input_valid=int(lengths.sum()),input_padded=y.numel(),
                crystal_groups=len(items),forward_s=fwd-dat,backward_s=back-fwd,step_s=done-st,view=collapse)


@torch.inference_mode()
def validate(net, rows):
    state=net.training
    net.eval()
    checks=[]
    for i in range(0,len(rows),BATCH):
        rr=rows[i:i+BATCH]
        material=selected_rows(rr,'A1',recode=True)
        x,y,props,systems=prepare(material,'cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=net(x,props,systems)
        each,token=complete(logits,y)
        hits=(logits.argmax(-1)==y).cpu()
        token=token.cpu()
        each=each.reshape(-1,2).cpu()
        for b,g in enumerate(rr):
            valid=g['K']
            detail=[]
            for k in range(valid):
                j=b*2+k
                ids,en,sys,roles,distance=material[j]
                c=hits[j,:len(roles)].tolist()
                l=token[j,:len(roles)].tolist()
                long=[q for q,d in distance.items() if d>=96]
                boundary=[p for p,val in enumerate(roles) if val==4]
                uv=[z for z,v in enumerate(roles) if v in (2,3)]
                detail.append(dict(tokens=len(roles),nll=float(each[b,k]),correct=sum(c),eos_hit=int(c[-1]),
                      uv_hit=sum(c[q] for q in uv),uv_n=len(uv),triplet_hit=sum(all(c[p-2:p+1]) for p in boundary),
                      triplet_n=len(boundary),long_hit=sum(c[p] for p in long),long_n=len(long)))
            checks.append(dict(group=g['group'],K=valid,detail=detail))
    net.train(state)
    return checks


def choose_temp(rows):
    diffs=[abs(x['detail'][0]['nll']-x['detail'][1]['nll']) for x in rows if x['K']==2]
    tau=math.ceil(max(2.,median(diffs)/math.log(3))*4)/4
    return tau,dict(median_gap=median(diffs),n=len(diffs),rule='max(2, median gap / ln 3), round upward quarter nat; target typical posterior max .75')


def store(model,opt,arm,label,stats):
    path=H/f'checkpoints/{arm}/{label}'
    path.mkdir(parents=True,exist_ok=False)
    fn=path/'model.pt'
    save_weight(fn,model)
    write(path/'validation.json',stats)
    return {'model_sha':sha(fn),'label':label}


def verify_cause(net,rows):
    was=net.training
    net.eval()
    x,y,p,s=prepare(selected_rows(rows[:1],'A1'),'cuda')
    z=x.clone()
    z[:,5:]=(z[:,5:]+1)%183
    with torch.inference_mode():
        a=net(x,p,s)[:,:5]
        b=net(z,p,s)[:,:5]
    err=float((a-b).abs().max())
    assert torch.allclose(a,b,rtol=5e-5,atol=8e-5)
    net.train(was)
    return err


def bench(card):
    train=read('equivalent_views/train.json')
    val=read('equivalent_views/val.json')
    armsets={'0':('A0','A2','A3'),'5':('A1','B2','B3')}
    out={}
    check=None
    for arm in armsets[card]:
        net,opt=initialize()
        if card=='5' and check is None:
            valid=validate(net,val)
            tau,how=choose_temp(valid)
            check={'tau':tau,'rule':how,'causal_max_abs':verify_cause(net,val)}
            write('metrics/validation_init.json',valid)
        tau={'B2':1.,'B3':check['tau'] if check else 2.}
        m=[step(net,opt,[train[int(t)] for t in q],arm,tau) for q in schedule(len(train),24)]
        peak=torch.cuda.max_memory_allocated()
        assert len(m)==24 and all(r['norm']>0 for r in m)
        if arm==armsets[card][0]:
            state=H/f'.runtime/bench_{card}_replay.pt'
            torch.save(net.state_dict(),state)
            copy,_=initialize()
            copy.load_state_dict(torch.load(state,weights_only=True,map_location='cpu'),strict=True)
            assert next(copy.parameters()).equal(next(net.parameters()))
            state.unlink()
            del copy
        out[arm]=dict(steps=m,s_mean=float(np.mean([r['step_s'] for r in m[6:]])),peak=peak,
                       first_loss=m[0]['loss'],last_loss=m[-1]['loss'])
        del net,opt
        torch.cuda.empty_cache()
    write(f'metrics/benchmark_gpu{card}.json',dict(arm_results=out,diagnostic=check,physical=card))


def train(arm):
    plan=read('configs/formal_lock.json')
    for path,d in plan['hashes'].items():
        assert sha(H/path)==d,path
    groups=read('equivalent_views/train.json')
    val=read('equivalent_views/val.json')
    init=read('metrics/validation_init.json')
    tape=np.load(H/'manifests/schedule.npy',allow_pickle=False)
    assert tape.shape==(plan['updates'],BATCH)
    net,opt=initialize()
    tape_energy={a:len(row['A0']) for a,row in enumerate(groups)}
    peak_time=0.
    cumulative={}
    milestones={plan['updates']*i//4 for i in range(1,5)}
    ck0=store(net,opt,arm,'step_0000',init)
    completed={'0':ck0}
    equal=None
    logpath=H/f'logs/train_{arm}.jsonl'
    with logpath.open('x',buffering=1) as fp:
        for idx,arr in enumerate(tape,1):
            res=step(net,opt,[groups[int(v)] for v in arr],arm,{'B2':1.,'B3':plan['tau']})
            expected=sum(2*(tape_energy[int(v)]-1) for v in arr)
            assert res['input_valid']==expected
            peak_time+=res['step_s']
            for key in ('input_valid','input_padded','crystal_groups','step_s','forward_s','backward_s'):
                cumulative[key]=cumulative.get(key,0)+res[key]
            print(__import__('json').dumps(dict(step=idx,**res),allow_nan=False),file=fp)
            crossing=equal is None and peak_time>=plan['equal_active_s']
            if idx in milestones or crossing:
                v=validate(net,val)
                c=store(net,opt,arm,f'step_{idx:04d}',v)
                c.update(active_s=peak_time,step=idx)
                completed[str(idx)]=c
                if crossing:
                    equal=c
                print(arm,idx,round(peak_time,2),flush=True)
    write(f'metrics/train_{arm}.json',dict(arm=arm,completed=completed,equal=equal,cumulative=cumulative,
          peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
          seed=SEED,physical=int(os.environ['P62_CARD']),updates=len(tape),init_sha=START_SHA))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=('benchmark','train'))
    ap.add_argument('id')
    v=ap.parse_args()
    bench(v.id) if v.phase=='benchmark' else train(v.id)
