"""Strict reconstruction of the deployed MatterGPT backbone and WiSE-FT."""
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
import math
from pathlib import Path
import sys
import torch
from arch46 import Replica
from data45 import START,START_SHA
from event43 import G
from model27 import model, read_weight
from p64 import H,P63,SEEDS,MILESTONES,read,sha,write


def group(name):
    return 'property' if name in ('prop_nn.weight','prop_nn.bias') else 'sequence'


def storage_groups(weights):
    groups=defaultdict(list)
    for key,v in weights.items():
        ident=(v.untyped_storage().data_ptr(),str(v.device))
        groups[ident].append((key,v.storage_offset(),tuple(v.stride())))
    return sorted(sorted(v) for v in groups.values() if len(v)>1)


def validate(a,b):
    if a.keys()!=b.keys() or storage_groups(a)!=storage_groups(b):
        raise ValueError('Parameter names or storage sharing differ')
    for k,x in a.items():
        y=b[k]
        if x.shape!=y.shape or x.dtype!=y.dtype:
            raise ValueError(f'Shape or dtype differs for {k}')
        if x.is_floating_point():
            if x.dtype!=torch.float32 or not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError(f'Expected finite FP32 weights for {k}')
        elif not torch.equal(x,y):
            raise ValueError(f'Nonfloating buffer differs for {k}')


def merge(a,b,coeff,checking=True):
    if checking:
        validate(a,b)
    if not all(math.isfinite(v) and 0<=v<=1 for v in coeff.values()) or set(coeff)!={'property','sequence'}:
        raise ValueError('Invalid merge coefficients')
    out={}
    for k,x in a.items():
        w=coeff[group(k)]
        if not x.is_floating_point() or w==0:
            out[k]=x.clone()
        elif w==1:
            out[k]=b[k].clone()
        else:
            out[k]=x.lerp(b[k],w)
    return out


def extract(checkpoint,arm=None,sd=101):
    path=Path(checkpoint['path'])
    if sha(path)!=checkpoint['sha']:
        raise ValueError(f'Checkpoint SHA mismatch for {path}')
    raw=read_weight(path)
    if arm is None:
        m=model()
        m.load_state_dict(raw,strict=True)
        return raw
    assert arm in ('A1','A2','A3','A5','A6')
    wrapper=Replica('M3' if arm=='A6' else 'M1',sd)
    wrapper.load_state_dict(raw,strict=True)
    expected=set(wrapper.base.state_dict())
    actual={k[5:]:v for k,v in raw.items() if k.startswith('base.')}
    extras=set(raw)-{'base.'+k for k in expected}
    if set(actual)!=expected or (extras and (arm!='A6' or any(not k.startswith('extra.0.') for k in extras))):
        raise ValueError(f'Unexpected wrapper parameters {extras}')
    assert (arm=='A6')==bool(extras),extras
    return actual


def base():
    return extract(dict(path=str(START),sha=START_SHA))


def state(sd,arm,step):
    if step==0:
        return dict(path=str(START),sha=START_SHA,step=0)
    f=P63/f'checkpoints/{sd}/{arm}/step_{step:04d}/state.json'
    return read(f)


def drift(a,b):
    q=defaultdict(lambda:[0.,0.,0])
    for k,x in a.items():
        if x.is_floating_point() and k.split('.')[-1]!='mask':
            y=b[k]
            d=(y.double()-x.double()).square().sum().item()
            r=x.double().square().sum().item()
            z=q[group(k)]
            z[0]+=d
            z[1]+=r
            z[2]+=x.numel()
    return {k:dict(delta2=d,start2=r,numel=n,relative=math.sqrt(d)/max(math.sqrt(r),1e-12)) for k,(d,r,n) in q.items()}


def norm_alpha(data,ac,ab):
    x=data['property']['delta2']
    y=data['sequence']['delta2']
    if x+y<=0:
        raise ValueError('Cannot norm-match zero task vector')
    return math.sqrt((ac*ac*x+ab*ab*y)/(x+y))


def load_spec(a,spec):
    if spec['arm']=='A0':
        m=model()
        m.load_state_dict(a,strict=True)
        return m.eval()
    sd,arm,step=spec['seed'],spec['arm'],spec['step']
    b=extract(spec['checkpoint'],arm,sd)
    weight=merge(a,b,spec['coeff'])
    m=model()
    m.load_state_dict(weight,strict=True)
    return m.eval()


def inventory():
    a=base()
    m=model().eval()
    manifest={k:dict(shape=list(x.shape),dtype=str(x.dtype),group=group(k),
          parameter=k in dict(m.named_parameters())) for k,x in a.items()}
    assert 'prop_nn.weight' in a and 'sym_nn.weight' in a
    assert manifest['prop_nn.weight']['shape']==[512,1]
    assert m.head.weight.untyped_storage().data_ptr()!=m.tok_emb.weight.untyped_storage().data_ptr()
    assert not storage_groups(a)
    write('manifests/parameter_groups.json',manifest)
    record={}
    shifts={}
    for sd in SEEDS:
        for arm in ('A1','A2','A3','A5','A6'):
            for step in MILESTONES:
                k=f'{sd}:{arm}:{step}'
                rec=state(sd,arm,step)
                record[k]=rec
                if step==0:
                    continue
                b=extract(rec,arm,sd)
                validate(a,b)
                shifts[k]=drift(a,b)
                if arm in ('A1','A6') and step==2000:
                    lo=merge(a,b,dict(property=0.,sequence=0.),False)
                    hi=merge(a,b,dict(property=1.,sequence=1.),False)
                    assert all(torch.equal(lo[k],a[k]) and torch.equal(hi[k],b[k]) for k in a)
                    del lo,hi
    write('manifests/checkpoints.json',record)
    write('metrics/parameter_drift.json',shifts)
    source=Path(sys.modules[m.__class__.__module__].__file__)
    write('manifests/input_lock.json',dict(start_path=str(START),start_sha=START_SHA,
        vocab={k:int(v) for k,v in G.stoi.items()},vocabulary_size=len(G.stoi),
        block_size=m.get_block_size(),model_source=str(source),model_sha=sha(source),
        sharing=storage_groups(a),lmhead_tied=False,
        state_float_names=sum(v.is_floating_point() for v in a.values()),
        nonfloating=[k for k,v in a.items() if not v.is_floating_point()]))
    print('checkpoint inventory',len(record),'drifts',len(shifts),flush=True)


if __name__=='__main__':
    inventory()
