"""Bounded GPU worker for independently initialized, paired P68 experiments."""
import argparse
from contextlib import contextmanager, nullcontext
import math
import numpy as np
import torch
from torch.nn import functional as F

from p68 import *
from latent68 import LatentModel, DIM, kl_gaussian, seq_nll
from model27 import model, read_weight
from arch46 import Replica
from train62 import selected_rows, prepare
from event43 import G, read_events
from kv import KVDecoder
import generate as p16
from sample30 import decode
from generate62 import consume


def setup():
    card = gate()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == 'NVIDIA H20'
    assert (p16.PLAN['t'], p16.PLAN['p'], p16.PLAN['k']) == (.9, .9, 50)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    return card


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def lock():
    contract = read('manifests/input_lock.json')
    for f, digest in contract['source'].items():
        assert sha(f) == digest, f
    assert sha(contract['init']) == contract['init_sha']
    return contract


def dataset(name, cfg):
    cell = cfg['data'][name]
    assert sha(cell['path']) == cell['sha']
    return read(cell['path'])


def initialize(arm, cfg):
    torch.manual_seed(cfg['cpu_seed'])
    base = model()
    w = read_weight(Path(cfg['init']))
    base.load_state_dict(w, strict=True)
    assert all(torch.equal(v,w[k]) for k,v in base.state_dict().items())
    net = LatentModel(base, cfg['mean'], cfg['sd']) if arm in ('A2','A3') else base
    net = net.cuda()
    torch.manual_seed(cfg['train_rng'])
    generator = torch.Generator(device='cuda').manual_seed(sid('posterior',SEED))
    weights = [p for p in net.parameters() if p.ndim>1]
    rest = [p for p in net.parameters() if p.ndim<=1]
    opt = torch.optim.AdamW([dict(params=weights, weight_decay=.1),
                             dict(params=rest, weight_decay=0.)],
                            lr=1e-4,betas=(.9,.95),fused=True)
    return net,opt,generator


def update(arm, net, opt, q_rng, entries, step):
    gate()
    start = clock()
    x, y, p, s = prepare(selected_rows(entries,'A0'),'cuda')
    count = sum(2*(len(r['A0'])-1) for r in entries)
    opt.zero_grad(set_to_none=True)
    at = clock()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        if arm=='A1':
            logits = net(x,prop=p,sym=s)[0]
            extra = torch.zeros(len(x),device=x.device)
            beta = 0.
        else:
            stoch = arm=='A3'
            q, qlog = net.posterior(y,p,s,stoch)
            h, hlog = net.prior(p,s,stoch)
            if stoch:
                eps = torch.randn(q.shape,device=x.device,generator=q_rng)
                z = q + (qlog * .5).exp() * eps
                extra = kl_gaussian(q,qlog,h,hlog).sum(-1)
                beta = min(1., (step-1)/400)
            else:
                z = q
                extra = (q-h).square().sum(-1)
                beta = 1.
            logits = net.decode(x,p,s,z)
    ell = seq_nll(logits,y)
    total = (ell.sum() + beta*extra.sum())/count
    ft=clock()
    total.backward()
    bt=clock()
    grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    end=clock()
    return dict(step=step, loss=float(total.detach()),nll_sum=float(ell.detach().sum()),
                extra_mean=float(extra.detach().mean()),beta=beta,grad=float(grad),tokens=count,
                structures=len(x),padded=y.numel(),forward_s=ft-at,backward_s=bt-ft,
                opt_s=end-bt,active_s=end-at,wall_s=end-start)


def distribution_js(logit1,logit2):
    p,q = logit1.float().log_softmax(-1),logit2.float().log_softmax(-1)
    m = torch.logaddexp(p,q)-math.log(2)
    return ((p.exp()*(p-m)+q.exp()*(q-m)).sum(-1)/2).clamp_min(0)


def labels(ids):
    out=[]
    for ev in read_events(ids):
        out.extend(('U','V','translation') if ev[1]=='EDGE' else (ev[1],))
    assert len(out)==len(ids)-1, (len(out),len(ids))
    return out


@torch.inference_mode()
def evaluate(arm, net, val, step, dir_):
    net.eval()
    metrics=[]
    epsg = torch.Generator(device='cuda').manual_seed(sid('held-latent'))
    for i in range(0,len(val),BATCH):
        gate()
        rr=val[i:i+BATCH]
        x,y,p,s=prepare(selected_rows(rr,'A0')[::2], 'cuda')
        additional={}
        if arm=='A1':
            nll=seq_nll(net(x,prop=p,sym=s)[0],y).tolist()
        else:
            stoch = arm=='A3'
            q,ql=net.posterior(y,p,s,stoch)
            h,hl=net.prior(p,s,stoch)
            sd=(hl*.5).exp() if stoch else torch.ones_like(h)
            eps=torch.randn(q.shape,device='cuda',generator=epsg)
            qdraw=q+(ql*.5).exp()*eps if stoch else q
            hdraw=h+sd*eps if stoch else h
            main=net.decode(x,p,s,qdraw)
            nll=seq_nll(main,y).tolist()
            pm=net.decode(x,p,s,h)
            additional=dict(q=q.tolist(),p=h.tolist(),qdraw=qdraw.tolist(),pdraw=hdraw.tolist(),
                            qmean_nll=seq_nll(net.decode(x,p,s,q),y).tolist(),
                            pmean_nll=seq_nll(pm,y).tolist(),
                            psample_nll=seq_nll(net.decode(x,p,s,hdraw),y).tolist())
            if stoch:
                alt=net.decode(x,p,s,h-sd*eps)
                plus=net.decode(x,p,s,hdraw)
                diverg=distribution_js(alt,plus).tolist()
                raw_delta=(alt-plus).abs().amax(-1).tolist()
                arg=(alt.argmax(-1)!=plus.argmax(-1)).tolist()
                q_means, p_means=q.tolist(),h.tolist()
                prop_change=p+0.1
                cond_diff=distribution_js(plus,net.decode(x,prop_change,s,hdraw)).tolist()
                gains=[]
                for j,r in enumerate(rr):
                    roles=labels(r['A0'])
                    groups={}
                    for tag in set(roles):
                        ind=[k for k,v in enumerate(roles) if v==tag]
                        groups[tag]=dict(n=len(ind),js_sum=sum(diverg[j][k] for k in ind),
                                         flips=sum(arg[j][k] for k in ind))
                    gains.append(dict(js_mean=float(np.mean(diverg[j][:len(roles)])),
                                     condition_js_mean=float(np.mean(cond_diff[j][:len(roles)])),
                                     logit_max=max(raw_delta[j][:len(roles)]),roles=groups))
                additional.update(ql=ql.tolist(),pl=hl.tolist(),sensitivity=gains,
                                  kl=kl_gaussian(q,ql,h,hl).tolist())
        for j,r in enumerate(rr):
            metrics.append(dict(group=r['group'],system=r['system'],energy=r['energy'],tokens=len(r['A0'])-1,
                                nll=nll[j],**{k:v[j] for k,v in additional.items()}))
    write(dir_/'held_validation.json',metrics)
    net.train()
    return dict(n=len(metrics),tokens=sum(x['tokens'] for x in metrics),raw_nll=sum(x['nll'] for x in metrics))


def checkpoint(arm, net, val, step, tag):
    directory = H/f'checkpoints/{arm}/{tag}'
    directory.mkdir(parents=True,exist_ok=False)
    f=directory/'model.pt'
    temp=directory/'model.partial'
    torch.save(net.state_dict(),temp)
    temp.rename(f)
    summary=evaluate(arm,net,val,step,directory)
    answer=dict(path=str(f),sha=sha(f),step=step,validation=summary)
    write(directory/'identity.json',answer)
    return answer


@contextmanager
def temperature(t):
    old = p16.PLAN['t']
    p16.PLAN['t'] = t
    try:
        yield
    finally:
        p16.PLAN['t'] = old


@torch.inference_mode()
def generate_block(net, rr, arm, dec, checkpoint_sha, temperature_value=.9, z=None, z_source=None):
    gate()
    t0 = clock()
    base = net.base if isinstance(net, LatentModel) else net
    context = net.bind(z) if isinstance(net,LatentModel) else nullcontext()
    with context, temperature(temperature_value):
        ids,traces,t=decode(KVDecoder(base), G, rr, rr[0]['sampling_seed'],dec)
    t.update(wall_complete_s=clock()-t0, card=os.environ['P68_CARD'],
             actual_consumed_tokens=sum(c.index(G.stoi['<'])+1 if G.stoi['<'] in c else len(c) for c in ids))
    records = [consume(r,arm,dec,x,zz,checkpoint_sha) for r,x,zz in zip(rr,ids,traces,strict=True)]
    for j,row in enumerate(records):
        row['z_source']=z_source
        row['z']=z[j].tolist() if z is not None else None
    return dict(timing=t,records=records)


def benchmark():
    card=setup()
    cfg=lock()
    groups=dataset('train',cfg)
    val=dataset('val',cfg)
    tt=np.load(H/'manifests/batch.npy',allow_pickle=False)
    trials={}
    for a in TRAIN:
        m,opt,rng=initialize(a,cfg)
        trials[a]=[update(a,m,opt,rng,[groups[k] for k in inds],step)
                   for step,inds in enumerate(tt[:24],1)]
        print('bench',a,np.mean([q['active_s'] for q in trials[a][6:]]),flush=True)
        if a!='A3':
            del m,opt
    m.eval()
    with torch.inference_mode():
        x,y,p,s=prepare(selected_rows(val[:2],'A0')[::2],'cuda')
        pz,pvar=m.prior(p,s)
        z0=torch.zeros_like(pz)
        lop=m.decode(x,p,s)
        npz=m.decode(x,p,s,z0)
        torch.testing.assert_close(lop,npz,rtol=0,atol=0)
        if torch.equal(m.decode(x,p,s,pz),m.decode(x,p,s,pz+1)):
            raise AssertionError('no initial effect of z')
        i=10; xf=x.clone(); xf[:,i:]=G.stoi['<']
        q0,v0=m.decode(x,p,s,pz)[:,:i],m.decode(xf,p,s,pz)[:,:i]
        torch.testing.assert_close(q0,v0,rtol=1e-5,atol=8e-5)
        base=KVDecoder(m.base)
        with m.bind(pz):
            cache=torch.cat([base(x[:,:ii+1],p,s)[0] for ii in range(16)],1)
        torch.testing.assert_close(cache,m.decode(x,p,s,pz)[:,:16],rtol=1e-5,atol=8e-5)
        cache_max=float((cache-m.decode(x,p,s,pz)[:,:16]).abs().max())
        rng_sensitivity=float((m.decode(x,p+.1,s,pz)-m.decode(x,p,s,pz)).abs().max())
        assert rng_sensitivity>0
        r=read('manifests/requests_smoke.json')
        sm=[]
        for k in range(0,len(r),GBATCH):
            rr=r[k:k+GBATCH]
            z=latent(m,rr,'prior_draw',None)
            got=generate_block(m,rr,'SMOKE','C2','discarded smoke',z=z,z_source='prior')
            sm.append(got['timing'])
            write(f'generation/SMOKE/C2/block_{k//GBATCH:03}.json',got)
    data=dict(card=card,steps=trials,gen=sm,causal_max=float((q0-v0).abs().max()),zero_max=float((lop-npz).abs().max()),
              cache_max=cache_max,
              condition_max=rng_sensitivity,mem=torch.cuda.max_memory_reserved())
    write('metrics/benchmark.json',data)
    print('P68 32-sample smoke complete', [x['wall_complete_s'] for x in sm], flush=True)


def train(arm):
    card=setup()
    cfg=lock()
    tstart=clock()
    common=read('manifests/hardware_budget.json')
    equal_target=common['equal_active_seconds']
    raw=H/'manifests/batch.npy'
    assert sha(raw)==cfg['batch_sha']
    tape=np.load(raw,allow_pickle=False)
    tr=dataset('train',cfg); va=dataset('val',cfg)
    net,opt,rgen=initialize(arm,cfg)
    params=sum(p.numel() for p in net.parameters())
    dormant=sum(p.numel() for module in (net.q_log,net.p_log) for p in module.parameters()) if arm=='A2' else 0
    detail={'0':checkpoint(arm,net,va,0,'step_0000')}
    total=Counter()
    equal=None
    with (H/f'logs/train_{arm}.jsonl').open('x',buffering=1) as f:
        for step,ix in enumerate(tape,1):
            z=update(arm,net,opt,rgen,[tr[k] for k in ix],step)
            total.update({k:z[k] for k in ('active_s','wall_s','forward_s','backward_s','opt_s','tokens','padded','structures')})
            print(json.dumps(z,allow_nan=False),file=f)
            if step in STEPS:
                detail[str(step)]=checkpoint(arm,net,va,step,f'step_{step:04d}')
                print('training',arm,step,round(total['active_s'],2),flush=True)
            if equal is None and total['active_s']>=equal_target:
                equal=detail.get(str(step)) or checkpoint(arm,net,va[:32],step,'equal_active')
                equal=dict(equal,active_s=total['active_s'],target_s=equal_target,tokens=total['tokens'])
    assert total['tokens']==cfg['expected_tokens'] and total['structures']==cfg['expected_structures']
    write(f'metrics/train_{arm}.json',dict(arm=arm,card=card,total=total,steps=len(tape),wall_s=clock()-tstart,
          equal=equal,params=params,dormant=dormant,milestones=detail,init_sha=cfg['init_sha'],batch_sha=cfg['batch_sha'],
          peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated()))


def normal(*keys):
    return np.random.default_rng(sid('z',*keys)).standard_normal(DIM).astype('float32')


def latent_inputs(rr):
    p=torch.tensor([[r['condition']['formation_energy_per_atom']] for r in rr],device='cuda',dtype=torch.float32)
    s=F.one_hot(torch.tensor([SYSTEMS.index(r['target_system']) for r in rr],device='cuda'),7).float()
    return p,s


@torch.inference_mode()
def latent(net,rr,mode,validation):
    p,s=latent_inputs(rr)
    loc,lv=net.prior(p,s,mode!='deterministic')
    if mode in ('prior_mean','deterministic'): return loc
    if mode=='zero': return torch.zeros_like(loc)
    if mode=='posterior_draw':
        ids=[validation[r['crystal_group']] for r in rr]
        _,y,pp,ss=prepare(selected_rows(ids,'A0')[::2],'cuda')
        assert torch.equal(p,pp) and torch.equal(s,ss)
        loc,lv=net.posterior(y,p,s)
    def eps(r):
        ids=r['request_id']
        if mode=='shuffled':
            i=r['candidate_id']
            swap=(i//5)*5+(i+1)%5
            ids=ids.rsplit('-',1)[0]+f'-{swap:04d}'
        if mode=='fixed':
            return normal('fixed',r['target_system'],r['condition']['formation_energy_per_atom'])
        if mode.startswith('condition_'):
            return normal('condition',r['target_system'])
        if mode=='repeated': return normal('repeated',ids)
        return normal(ids)
    zz=loc+(lv*.5).exp()*torch.tensor(np.stack([eps(r) for r in rr]),device='cuda')
    if mode=='interpolation':
        for j,r in enumerate(rr):
            i=r['candidate_id']; panel=i//5
            lo=torch.tensor(normal('interp',panel,0),device='cuda')
            hi=torch.tensor(normal('interp',panel,1),device='cuda')
            alpha=(i%5)/4
            zz[j]=loc[j]+(lv[j]*.5).exp()*torch.lerp(lo,hi,alpha)
    return zz


def read_trained(spec,cfg):
    path=Path(spec['path'])
    assert sha(path)==spec['sha'],path
    weights=read_weight(path)
    kind=spec['kind']
    if kind=='mtp':
        wrapper=Replica('M3',42)
        wrapper.load_state_dict(weights,strict=True)
        return wrapper.base.cuda().eval()
    if kind=='latent':
        m=LatentModel(mean=cfg['mean'],sd=cfg['sd'])
    else:
        m=model()
        weights=weights.get('model_state_dict',weights)
    m.load_state_dict(weights,strict=True)
    return m.cuda().eval()


@torch.inference_mode()
def gen_arm(arm):
    card=setup()
    cfg=lock()
    plan=read('manifests/formal_execution.json')
    spec=plan['weights'][arm]
    m=read_trained(spec,cfg)
    validation={r['group']:r for r in dataset('val',cfg)} if arm=='A3' else None
    t0=clock()
    for cell in plan['cells']:
        if cell['weights']!=arm: continue
        name,dec,src = cell['arm'],cell['decoder'],cell['roster']
        f=H/f'manifests/requests_{src}.json'
        assert sha(f)==cfg['rosters'][f.stem]
        roster=read(f)[:cell['n']]
        step=1 if src=='interpolation' else GBATCH
        mode=cell['mode']
        for j in range(0,len(roster),step):
            rr=roster[j:j+step]
            z=latent(m,rr,mode if not src.startswith('condition_') else 'fixed_response',validation) if mode else None
            # Condition-intervention latent is held identical across lower/higher c.
            if src.startswith('condition_'):
                data=[r | {'condition':{'formation_energy_per_atom':-1.}} for r in rr]
                z=latent(m,data,'fixed',validation)
            out=generate_block(m,rr,name,dec,spec['sha'],cell['temperature'],z,mode)
            write(f'generation/{name}/{dec}/block_{j//step:03d}.json',out)
        print('generation',name,dec,len(roster),round(clock()-t0,1),flush=True)
    write(f'metrics/generation_{arm}.json',dict(arm=arm,card=card,wall_s=clock()-t0,
                                               peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('benchmark','train','generate'))
    p.add_argument('arm',nargs='?')
    a=p.parse_args()
    if a.stage=='benchmark': benchmark()
    elif a.stage=='train': train(a.arm)
    else: gen_arm(a.arm)
