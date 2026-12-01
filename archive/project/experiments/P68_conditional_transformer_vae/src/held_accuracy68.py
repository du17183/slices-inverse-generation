"""Teacher-forced reconstruction accuracy on the frozen held-out validation set."""
import numpy as np
import torch
from p68 import *
from latent68 import LatentModel
from model27 import model,read_weight
from train62 import selected_rows, prepare
from event43 import read_events


def make(arm,cfg,plan):
    d=plan['weights'][arm]
    assert sha(d['path'])==d['sha']
    net=LatentModel(mean=cfg['mean'],sd=cfg['sd']) if arm in ('A2','A3') else model()
    net.load_state_dict(read_weight(d['path']),strict=True)
    return net.eval()


def score(ids,mask):
    labels=[]
    for ev in read_events(ids):
        labels.extend(('U','V','translation') if ev[1]=='EDGE' else (ev[1],))
    assert len(labels)==len(mask)
    n=Counter()
    for role,b in zip(labels,mask):
        n[f'{role}_n']+=1
        n[f'{role}_hits']+=b
    return n


@torch.inference_mode()
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(3)
    cfg=read('manifests/input_lock.json'); plan=read('manifests/formal_execution.json')
    val=read(cfg['data']['val']['path'])
    modes={'A1':['MLE'],'A2':['posterior_mean','prior_mean'],'A3':['posterior_sample','posterior_mean','prior_sample','prior_mean']}
    for arm in TRAIN:
        t=time.monotonic()
        net=make(arm,cfg,plan)
        flat=read(f'checkpoints/{arm}/step_2000/held_validation.json')
        stored={r['group']:r for r in flat}
        rows_=[]
        for i in range(0,len(val),12):
            q=val[i:i+12]
            x,y,p,s=prepare(selected_rows(q,'A0')[::2],'cpu')
            for m in modes[arm]:
                if m=='MLE': logits=net(x,prop=p,sym=s)[0]
                else:
                    field={'posterior_mean':'q','prior_mean':'p','posterior_sample':'qdraw','prior_sample':'pdraw'}[m]
                    z=torch.tensor([stored[r['group']][field] for r in q])
                    logits=net.decode(x,p,s,z)
                eq=logits.argmax(-1).eq(y).tolist()
                for j,r in enumerate(q):
                    v=eq[j][:len(r['A0'])-1]
                    rows_.append(dict(arm=arm,mode=m,group=r['group'],tokens=len(v),correct=sum(v),exact=all(v),**score(r['A0'],v)))
        table(f'latent_analysis/held_accuracy_{arm}.csv',rows_)
        print('P68 teacher-forced accuracy',arm,len(rows_),round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()
