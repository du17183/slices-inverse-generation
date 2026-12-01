"""GPU-only child: original natural sampler and node-prefix causal continuation."""
import argparse
from contextlib import contextmanager
import time

import torch
import generate as p16
from kv import KVDecoder
from mask30 import Masks, Prefix
from sample30 import decode,package
from common71 import *

@contextmanager
def temperature(value):
    original=p16.PLAN['t']
    p16.PLAN['t']=value
    try:
        yield
    finally:
        p16.PLAN['t']=original

@torch.inference_mode()
def continuation(network,g,block,arm,deadline=None):
    """Whole unmasked sampled continuation for C0, frozen C2 masks for C2."""
    r0=block['requests']
    prefix=block['prefix']
    p16.p15.set_seed(block['rng'])
    bos,props,sym=p16.p15.inputs(r0,g)
    x=torch.cat((bos,bos.new_tensor(prefix).expand(len(r0),-1)),dim=1)
    masks=Masks(g)
    states=[Prefix(g) for _ in r0] if arm=='C2' else []
    logs=[dict(changed_top_choice=0,eos_rejected_steps=[],dead_step=None,masked_steps=0,
               raw_argmax_element_at_cap_steps=0) for _ in r0]
    for state in states:
        for k in prefix:
            state.append(g.itos[k])
        assert state.phase=='atoms' and state.n==block['n_nodes']
    cache=KVDecoder(network)
    start=time.perf_counter()
    for i in range(len(prefix)):
        cache(x[:,:i+1],props,sym)
    eos=g.stoi['<']
    for step in range(len(prefix),WINDOW):
        if deadline is not None and step%8==0 and time.time()>=deadline:
            raise TimeoutError('GPU lease deadline')
        logits=cache(x,props,sym)[0][:,-1,:]/p16.PLAN['t']
        if states:
            deny=torch.ones((len(r0),len(g.stoi)),dtype=torch.bool)
            active=[]
            for i,(state,r) in enumerate(zip(states,logs)):
                allow=masks.allowed_ids(state,WINDOW-step) if r['dead_step'] is None else (eos,)
                if not allow:
                    r['dead_step']=step
                    allow=(eos,)
                deny[i,list(allow)]=False
                if state.phase!='ended' and r['dead_step'] is None:
                    active.append(i)
                    r['masked_steps']+=1
                    if eos not in allow:r['eos_rejected_steps'].append(step)
            deny=deny.to(x.device)
            top=logits.argmax(dim=1)
            blocked=deny.gather(1,top[:,None])[:,0]
            logits=logits.masked_fill(deny,-torch.inf)
        z=torch.softmax(p16.p15.filtered(logits,p16.PLAN['k'],p16.PLAN['p']),dim=-1)
        token=torch.multinomial(z,1)
        if states:
            sampled,best,changed=torch.stack((token[:,0],top,blocked.to(top.dtype))).tolist()
            for i in active:
                r=logs[i]
                s=states[i]
                r['changed_top_choice']+=int(changed[i])
                r['raw_argmax_element_at_cap_steps']+=int(
                    s.phase=='atoms' and s.n>=len(g.indices) and g.itos[best[i]] in g.elements)
            for state,i in zip(states,sampled,strict=True):
                state.append(g.itos[i])
        x=torch.cat((x,token),dim=1)
    contents=x[:,1:].tolist()
    for words,r in zip(contents,logs,strict=True):
        s=Prefix(g)
        for i in words:s.append(g.itos[i])
        r.update(final_phase=s.phase,n_nodes=s.n,covered=len(s.covered),duplicates=s.duplicates,
                 first_unaddressable_node=s.n>len(g.indices))
    assert cache.index==WINDOW
    return contents,logs,dict(wall_s=time.perf_counter()-start,physical_steps=cache.index,
                   prefill_tokens=len(prefix),sampled_positions=WINDOW-len(prefix),
                   calculated_row_tokens=WINDOW*len(r0),requests=len(r0))


def anchored_status(rec,block,g):
    if not block['prefix']:return 'NOT_ANCHORED'
    prefix=block['prefix']
    if rec['token_ids'][:len(prefix)]!=prefix:raise ValueError('Prefill identity discrepancy')
    words=rec['slices'].split()
    atoms=words[len(prefix)-block['n_nodes']:len(prefix)]
    if atoms!=block['elements']:return 'NODE_PREFIX_READOUT_MISMATCH'
    if len(words)<=len(prefix):return 'NO_EDGE_CONTINUATION'
    if words[len(prefix)] in g.elements:return 'EXTRA_DECLARED_NODE'
    if words[len(prefix)] not in g.indices:return 'NO_FIRST_U'
    tail=words[len(prefix):]
    if len(tail)%3 or any(u not in g.indices or v not in g.indices or b not in g.labels or
                max(g.indices[u],g.indices[v])>=block['n_nodes'] for u,v,b in zip(tail[::3],tail[1::3],tail[2::3])):
        return 'INVALID_ANCHORED_EDGE_TAPE'
    return 'FIXED_INPUT_MATCH'


def run(jobfile):
    stop()
    card=os.environ['P71_CARD']
    assert card in CARDS and os.environ['CUDA_VISIBLE_DEVICES']==CARDS[card]
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA H20'
    uuid=str(torch.cuda.get_device_properties(0).uuid)
    assert uuid==CARDS[card][4:]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    lock=read('manifests/input_lock.json')
    deadline=float(os.environ['P71_DEADLINE'])
    model=None
    run_id=None
    for block in read(jobfile):
        stop()
        if time.time()>=deadline:raise TimeoutError('GPU deadline')
        dest=H/f"generation/{block['track']}/{block['id']}"
        if all((dest/f'{a}.json').exists() for a in block['arms']):continue
        if model is None or run_id!=block['run']:
            del model
            run_id=block['run']
            model,g,_,source=p16.p15.load_run(run_id)
            weight=lock['weights'][run_id]['checkpoint']['sha256']
            assert weight==source['weight_sha256']
        order=block['arms'] if int(block['rng']//64)%2 else block['arms'][::-1]
        for arm in order:
            stop()
            output=dest/f'{arm}.json'
            if output.exists():continue
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            dec=arm if arm!='T108' else 'C2'
            with temperature(1.08 if arm=='T108' else .9):
                if block['prefix']:
                    ids,infos,timing=continuation(model,g,block,dec,deadline)
                else:
                    ids,infos,timing=decode(KVDecoder(model),g,block['requests'],block['rng'],dec)
            torch.cuda.synchronize()
            if time.time()>=deadline:raise TimeoutError('GPU lease deadline after block')
            records=list(package(block,dec,ids,infos,g,weight,f"P71:{block['id']}"))
            assert len(records)==len(block['requests'])
            for rec,r in zip(records,block['requests'],strict=True):
                v=anchored_status(rec,block,g)
                rec.update(track=block['track'],candidate_id=r['candidate_id'],arm=arm,
                           sample_id=f"P71:{r['request_id']}:{arm}",request_id=r['request_id'],
                           request_group=block['id'],anchor=block.get('anchor'),prefix_status=v,
                           n_declared_prefix=block.get('n_nodes'),prefix_tokens=block['prefix'],
                           temperature=1.08 if arm=='T108' else .9,card=card,checkpoint_sha=weight)
            timing.update(wall_complete_s=time.perf_counter()-start,
                            peak_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved(),
                            physical_card=card,uuid=CARDS[card],roc='FP32 TF32 off')
            write(output,dict(timing=timing,records=records,weight=weight,block=block['id']))
            print(block['id'],arm,len(records),round(timing['wall_complete_s'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('jobs')
    run(p.parse_args().jobs)
