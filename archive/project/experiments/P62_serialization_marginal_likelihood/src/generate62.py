"""Frozen C0/C2 sampler on one checkpoint at a time with an atomic raw tape."""
import argparse
import os
from pathlib import Path
import time

import torch

from arch46 import Replica
from common62 import E,H,ARMS,read,sha,write,sid
from data45 import START,START_SHA
from event43 import G
from kv import KVDecoder
from model27 import model as base_model,read_weight
from readout28 import decode_completion
from sample30 import decode
from serialize62 import BOS,c2_replay,read_events


def sources():
    n=read('configs/formal_lock.json')['updates']
    files={a:[H/f'checkpoints/{a}/step_{n:04d}/model.pt','mle'] for a in ARMS}
    files['K2']=[E/'P46_mtp_k2_replication/runs/seed_42/M3/step_2000/model.pt','mtp']
    files['W3']=[E/'P48_mtp_auxiliary_task_optimization/runs/W3/step_2000/model.pt','mtp']
    files['FROZEN']=[E/'baseline_eform_seed42/baseline.pt','official']
    return files


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=read('configs/formal_lock.json')
    n=plan['updates']
    def score(arm):
        val=read(f'checkpoints/{arm}/step_{n:04d}/validation.json')
        return sum(r['detail'][0]['nll'] for r in val)/sum(r['detail'][0]['tokens'] for r in val)
    selector={a:score(a) for a in ('A1','A2')}
    strongest=min(selector,key=lambda a:(selector[a],a))
    locks={}
    for a,(f,kind) in sources().items():
        identity=sha(f)
        if a in ARMS:
            assert identity==read(f'metrics/train_{a}.json')['completed'][str(n)]['model_sha']
        elif a=='K2':
            assert identity=='255ba6b7ba3f53b73b5db9fbc19ef11fea4a2b3b129eef31a4ddbae8d65cd22c'
        elif a=='W3':
            assert identity==read(f.parent/'identities.json')['model_sha']
        elif a=='FROZEN':
            assert identity==read(f.parent/'provenance.json')['weight_sha256']
        model=base_model() if kind=='official' else Replica('M3' if kind=='mtp' else 'M1',42)
        weights=read_weight(f)
        if kind=='official' and 'model_state_dict' in weights:
            weights=weights['model_state_dict']
        model.load_state_dict(weights,strict=True)
        locks[a]=dict(path=str(f),model=kind,sha=identity)
    write('manifests/generation_lock.json',dict(strongest_tls=strongest,validation_nll=selector,weights=locks,
          roster_sha=sha(H/'manifests/requests.json'),sampling={'first_eos':'P28','constraints':'P30','seed':'manifest'}))
    print('frozen evaluation',strongest,selector,flush=True)


def consume(request,arm,dec,ids,trace,weight):
    body,first,status=decode_completion(ids)
    replay_err=None
    if status=='OK':
        try:
            replay_err=c2_replay([BOS,*ids[:first+1]])
        except (ValueError,KeyError,AssertionError,IndexError) as err:
            replay_err=str(err)
    else:
        replay_err=status
    if trace['dead_step'] is not None:
        status='CONSTRAINT_DEAD_END'
    return dict(**request,model_arm=arm,decoder=dec,arm=dec,
        sample_id=f"{arm}:{dec}:{request['candidate_id']:04d}",checkpoint_sha=weight,token_ids=ids,
        slices=body or '',first_eos=first,readout_status=status,c2_failure=replay_err,
        c2_replay_pass=status=='OK' and replay_err is None,dead_step=trace['dead_step'],trace=trace,
        rng_seed=sid('recon',request['request_id'])%(2**31))


@torch.inference_mode()
def generate(card):
    assert os.environ['P62_CARD']==card and torch.cuda.device_count()==1
    torch.backends.cuda.matmul.allow_tf32=False
    p=read('configs/formal_lock.json')
    todo=read('manifests/generation_lock.json')
    tasks=read('manifests/requests.json')
    assert todo['roster_sha']==sha(H/'manifests/requests.json')
    arms={'0':('A0','A2','A3','K2','FROZEN'),'5':('A1','B2','B3','W3')}[card]
    for a in arms:
        v=todo['weights'][a]
        f=Path(v['path'])
        assert sha(f)==v['sha']
        ck=read_weight(f)
        m=base_model() if v['model']=='official' else Replica('M3' if v['model']=='mtp' else 'M1',42)
        if v['model']=='official' and 'model_state_dict' in ck:
            ck=ck['model_state_dict']
        m.load_state_dict(ck,strict=True)
        del ck
        m=m.cuda().eval()
        base=m if v['model']=='official' else m.base
        for dec in ('C0','C2'):
            target=H/f'generation/{a}/{dec}'
            target.mkdir(parents=True,exist_ok=False)
            for block,start in enumerate(range(0,len(tasks),p['gen_batch'])):
                if (H/'STOP').exists():
                    raise RuntimeError("P62 user stop requested")
                rows=tasks[start:start+p['gen_batch']]
                ev1,ev2=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                torch.cuda.synchronize()
                before=time.monotonic()
                ev1.record()
                ids,traces,times=decode(KVDecoder(base),G,rows,rows[0]['sampling_seed'],dec)
                ev2.record()
                ev2.synchronize()
                times.update(device_span_s=ev1.elapsed_time(ev2)/1000.,wall_complete_s=time.monotonic()-before,
                             physical=str(card),actual_consumed_tokens=sum((i.index(G.stoi['<'])+1) if G.stoi['<'] in i else len(i) for i in ids))
                write(target/f'block_{block:03}.json',dict(records=[consume(x,a,dec,t,s,v['sha']) for x,t,s in zip(rows,ids,traces,strict=True)],
                                                          timing=times))
            print(a,dec,len(tasks),'complete',flush=True)
        del m,base
        torch.cuda.empty_cache()


if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('phase',choices=('prepare','0','5'))
    a=q.parse_args().phase
    prepare() if a=='prepare' else generate(a)
