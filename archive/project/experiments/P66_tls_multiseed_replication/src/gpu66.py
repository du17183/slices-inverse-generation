"""Existing MatterGPT, MLE and C0/C2 under a separate paired P66 revision."""
from contextlib import contextmanager
from collections import defaultdict
from pathlib import Path
import math
import time
import torch
import numpy as np

from p66 import *
from arch46 import Replica
from train62 import selected_rows,prepare
from serialize62 import c2_replay
from event43 import G,read_events
from loss62 import complete
from model27 import read_weight
import generate as p16
from sample30 import decode
from kv import KVDecoder
from generate62 import consume


def setup():
    card=gpu_gate()
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA H20'
    assert p16.PLAN['t']==.9 and p16.PLAN['p']==.9 and p16.PLAN['k']==50
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    return card


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def model_and_opt(sd):
    lock=read('manifests/input_lock.json')
    torch.manual_seed(lock['seed'][str(sd)]['torch_cpu_seed'])
    m=Replica('M1',sd)
    w=read_weight(Path(lock['init']))
    assert set(w)==set(m.base.state_dict())
    m.base.load_state_dict(w,strict=True)
    init_bits={k:v.detach().cpu() for k,v in m.base.state_dict().items()}
    assert all(torch.equal(w[k],x) for k,x in init_bits.items())
    m=m.cuda()
    torch.manual_seed(lock['seed'][str(sd)]['torch_dropout_seed'])
    matrix=[x for x in m.parameters() if x.ndim>1]
    rest=[x for x in m.parameters() if x.ndim<=1]
    opt=torch.optim.AdamW([dict(params=matrix,weight_decay=.1),dict(params=rest,weight_decay=0.)],
                         lr=1e-4,betas=(.9,.95),fused=True)
    torch.cuda.reset_peak_memory_stats()
    return m,opt


def update(net,opt,items,arm):
    gpu_gate()
    start=clock()
    data=selected_rows(items,arm)
    x,y,p,s=prepare(data,'cuda')
    expected=sum(2*(len(r['A0'])-1) for r in items)
    opt.zero_grad(set_to_none=True)
    prepared=clock()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=net(x,p,s)
    ell,_=complete(logits,y)
    # P62 pure MLE uses the average of two sequence losses divided by average valid length.
    actual=int(y.ne(-100).sum())
    assert actual==expected
    loss=ell.view(-1,2).mean(1).sum()/(actual/2)
    mid=clock()
    loss.backward()
    back=clock()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    end=clock()
    return dict(loss=float(loss.detach()),clip_norm=float(norm),valid_tokens=actual,padded_tokens=y.numel(),
                groups=len(items),data_s=prepared-start,forward_s=mid-prepared,backward_s=back-mid,
                optimizer_s=end-back,active_s=end-prepared,step_s=end-start)


def token_roles(ids):
    roles=[]
    nodes={}
    for ev in read_events(ids):
        k=ev[1]
        if k=='NODE': nodes[ev[5][0]]=ev[2]
        if k=='EDGE':
            roles.extend([('U',ev[2]-nodes[ev[5][0]]),('V',ev[2]+1-nodes[ev[5][1]]),('periodic',0)])
        else:
            roles.append((k,0))
    assert len(roles)==len(ids)-1
    return roles


@torch.inference_mode()
def validate(net,rows,view):
    net.eval()
    out=[]
    for i in range(0,len(rows),BATCH):
        gpu_gate()
        rr=rows[i:i+BATCH]
        slots=selected_rows(rr,view)
        if view=='A1':
            modes=['A0','A1']*len(rr)
        else:
            slots=slots[::2];modes=[view]*len(slots)
        x,y,p,s=prepare(slots,'cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=net(x,p,s)
        ell,_=complete(logits,y)
        ok=logits.argmax(-1).eq(y).tolist()
        for j,(((ids,*other),hits,nll),name) in enumerate(zip(zip(slots,ok,ell.tolist(),strict=True),modes,strict=True)):
            roles=token_roles(ids); flags=hits[:len(roles)]
            d=Counter()
            for k,((role,dist),correct) in enumerate(zip(roles,flags,strict=True)):
                d[role+'_n']+=1;d[role+'_hit']+=correct
                if role=='periodic':
                    d['edge_n']+=1;d['edge_hit']+=all(flags[k-2:k+1])
                if role in ('U','V'):
                    for threshold in (128,256,384):
                        if dist>=threshold:
                            d[f'long{threshold}_n']+=1;d[f'long{threshold}_hit']+=correct
            iid=j//2 if view=='A1' else j
            out.append(dict(group=rr[iid]['group'],view=name,tokens=len(roles),nll=nll,correct=sum(flags),**d))
    net.train()
    return out


def save(net,sd,arm,step,val):
    dest=H/f'checkpoints/{sd}/{arm}/step_{step:04d}'
    dest.mkdir(parents=True)
    f=dest/'model.pt'
    t=dest/'model.pending'
    torch.save(net.state_dict(),t)
    t.rename(f)
    for v in (('common_A0_A1','A1'),('BFS','A2'),('TLS','A3')):
        write(dest/f'validation_{v[0]}.json',validate(net,val,v[1]))
    z=dict(checkpoint=str(f),sha=sha(f),step=step)
    write(dest/'identity.json',z)
    return z


def train(sd,arm):
    card=setup()
    lock=read('manifests/input_lock.json')
    row=lock['seed'][str(sd)]
    tape=np.load(row['path'],allow_pickle=False)
    assert sha(row['path'])==row['batch_sha'] and tape.shape==(2000,BATCH)
    start=clock()
    trainrows=read('serialization/train_views.json')
    val=read('serialization/val_views.json')
    net,opt=model_and_opt(sd)
    milestones={'0':save(net,sd,arm,0,val)}
    acc=defaultdict(float)
    with (H/f'logs/train_{sd}_{arm}.jsonl').open('x',buffering=1) as fp:
        for step,list_ in enumerate(tape,1):
            z=update(net,opt,[trainrows[i] for i in list_],arm)
            for k,v in z.items():
                if k not in ('loss','clip_norm'): acc[k]+=v
            print(json.dumps(dict(step=step,**z),allow_nan=False),file=fp)
            if step in MILESTONES:
                milestones[str(step)]=save(net,sd,arm,step,val)
                print('P66 training',card,sd,arm,step,round(clock()-start,2),flush=True)
    for k,v in [('valid_tokens','effective_tokens'),('padded_tokens','padded_tokens'),('groups','group_exposure')]:
        assert acc[k]==row[v],(k,v,acc[k],row[v])
    receipt=dict(seed=sd,arm=arm,milestones=milestones,counts=acc,init_sha=lock['init_sha'],
                 batch_sha=row['batch_sha'],card=card,updates=len(tape),wall_s=clock()-start,
                 memory_reserved=torch.cuda.max_memory_reserved(),memory_allocated=torch.cuda.max_memory_allocated())
    write(f'metrics/train_{sd}_{arm}.json',receipt)


@contextmanager
def temperature(t):
    x=p16.PLAN['t']
    try:
        p16.PLAN['t']=t
        yield
    finally:
        p16.PLAN['t']=x


@torch.inference_mode()
def block(m,r,a,d,identity,t):
    gpu_gate()
    before=clock()
    event=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
    event.record()
    with temperature(t):
        ids,traces,clocks=decode(KVDecoder(m),G,r,r[0]['sampling_seed'],d)
    end.record();end.synchronize()
    clocks.update(device_span_s=event.elapsed_time(end)/1000.,wall_complete_s=time.monotonic()-before,
            card=os.environ['P66_CARD'],actual_consumed_tokens=sum(min(z.index(G.stoi['<'])+1,len(z)) if G.stoi['<'] in z else len(z) for z in ids))
    return dict(records=[consume(x,a,d,y,z,identity) for x,y,z in zip(r,ids,traces,strict=True)],timing=clocks)


def benchmark(sd):
    card=setup()
    groups=read('serialization/train_views.json')
    schedule=np.load(H/f'manifests/batch_{sd}.npy',allow_pickle=False)
    mainval=read('serialization/val_views.json')
    m,opt=model_and_opt(sd)
    t=clock()
    validation=validate(m,mainval[:16],'A1')
    valtime=clock()-t
    assert sum(r['triplet_n'] if 'triplet_n' in r else r['edge_n'] for r in validation)>0
    m.eval()
    slots=selected_rows(mainval[:2],'A0')
    x,y,p,s=prepare(slots,'cuda')
    with torch.inference_mode():
        x2=x.clone()
        i=10;x2[:,i:]=G.stoi['<']
        q=m(x,p,s)[:,:i];v=m(x2,p,s)[:,:i]
        causal_max=float((q-v).abs().max())
        torch.testing.assert_close(q,v,atol=8e-5,rtol=1e-5)
    m.train()
    steps={a:[update(m,opt,[groups[k] for k in i],a) for i in schedule[:24]] for a in ('A2','A3')}
    m.eval()
    vals=[]
    for d in DECS:
        for i in range(2):
            r=read(f'manifests/requests_{sd}_500.json')[20*i:20*(i+1)]
            v=block(m.base,r,'BENCH',d,'benchmark only',.90)
            vals.append(v['timing']|dict(dec=d))
    out=dict(card=card,steps=steps,gen=vals,validation_batch_s=valtime,causal_max=causal_max,
             peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    write(f'metrics/benchmark_gpu{card}.json',out)
    print('P66 GPU benchmark',card,'mean',[(k,np.mean([q['step_s'] for q in rr[6:]])) for k,rr in steps.items()],flush=True)


def generate_one(sd,a):
    card=setup()
    plan=read('manifests/formal_execution.json')
    spec=plan['weights'][f'{sd}:{a}']
    path=Path(spec['path'])
    assert sha(path)==spec['sha']
    typ='M1' if a not in ('K2','W3') else 'M3'
    m=Replica(typ,sd)
    raw=read_weight(path)
    if a in ('F','T12'):
        m.base.load_state_dict(raw,strict=True)
    else:
        m.load_state_dict(raw,strict=True)
    m=m.cuda().eval()
    r=read(f'manifests/requests_{sd}_{plan["n"]}.json')
    assert sha(H/f'manifests/requests_{sd}_{plan["n"]}.json')==plan['requests'][str(sd)]
    for d in spec['decoders']:
        path=H/f'generation/{sd}/{a}/{d}'
        path.mkdir(parents=True,exist_ok=True)
        for i in range(0,len(r),GBATCH):
            rr=r[i:i+GBATCH]
            fn=path/f'block_{i//GBATCH:03d}.json'
            if fn.exists():
                q=read(fn)['records']
                assert [v['request_id'] for v in q]==[v['request_id'] for v in rr]
                assert all(v['checkpoint_sha']==spec['sha'] for v in q)
                continue
            out=block(m.base,rr,a,d,spec['sha'],spec['t'])
            write(fn,out)
        print('P66 generation',sd,a,d,len(r),card,flush=True)


if __name__=='__main__':
    import sys
    mode,sd,*x=sys.argv[1:]
    if mode=='benchmark': benchmark(int(sd))
    elif mode=='train': train(int(sd),x[0])
    elif mode=='generate': generate_one(int(sd),x[0])
    else: raise ValueError(mode)
