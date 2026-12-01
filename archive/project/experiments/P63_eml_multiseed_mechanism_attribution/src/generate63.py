"""Frozen P30 decoding on P63 checkpoint tapes."""
import os
from pathlib import Path
import time

import torch

from p63 import GEN_BATCH, TARGET, read, root, seed, sha, write
from generate62 import consume
from event43 import G
from kv import KVDecoder
from model27 import read_weight
from sample30 import decode


def roster(groups, count, sd, panel):
    assert count % 20 == 0
    ordered = sorted(groups, key=lambda row: seed('condition', panel, sd, row['group']))[:count // 4]
    assert len(ordered) == count // 4
    output = []
    for row in ordered:
        for _ in range(4):
            i = len(output)
            output.append(dict(candidate_id=i, request_id=f'P63-{panel}-{sd}-{i:04d}',
                crystal_group=row['group'], target_system=row['system'].lower(),
                condition={'formation_energy_per_atom': TARGET}, block=i//GEN_BATCH,
                sampling_seed=seed('sampling',panel,sd,i//GEN_BATCH)%(2**32)))
    assert len({r['sampling_seed'] for r in output}) == count // GEN_BATCH
    return output


class Entropy:
    def __init__(self, model):
        self.model = model
        self.frames = []

    def __call__(self, *args, **kwargs):
        result = self.model(*args, **kwargs)
        scores = (result[0] if isinstance(result, tuple) else result)
        if scores.ndim == 3:
            scores = scores[:, -1]
        logp = scores.float().log_softmax(-1)
        self.frames.append(-torch.special.xlogy(logp.exp(),logp.exp()).sum(-1))
        return result


@torch.inference_mode()
def decode_block(base, rows, arm, decoder, weight, block, diagnostics=False):
    model = KVDecoder(base)
    if diagnostics:
        model = Entropy(model)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    before = time.monotonic()
    events[0].record()
    token_ids, traces, times = decode(model,G,rows,rows[0]['sampling_seed'],decoder)
    events[1].record()
    events[1].synchronize()
    times.update(device_span_s=events[0].elapsed_time(events[1])/1000.,
        wall_complete_s=time.monotonic()-before, physical=os.environ['P63_CARD'],
        actual_consumed_tokens=sum((v.index(G.stoi['<'])+1) if G.stoi['<'] in v else len(v) for v in token_ids))
    rows = [consume(r,arm,decoder,t,s,weight) for r,t,s in zip(rows,token_ids,traces,strict=True)]
    if diagnostics:
        ent = torch.stack(model.frames,1).cpu().tolist()
        for r, v in zip(rows,ent,strict=True):
            first = r['first_eos']
            limited = v[:first+1] if first is not None else v
            r['unmasked_entropy_mean'] = sum(limited)/len(limited)
    return rows,times


def job(key):
    from train63 import net_for, check_budget
    tasks=read('manifests/generation_jobs.json')
    spec=tasks[key]
    baseinfo=read(spec['state'])
    modelpath=Path(baseinfo['path'])
    digest=sha(modelpath)
    assert digest==baseinfo['sha']
    assert sha(spec['requests'])==spec['requests_sha']
    weights=read_weight(modelpath)
    arm=spec['arm']
    m=net_for(arm,spec['seed'])
    if spec['start']:
        m.base.load_state_dict(weights,strict=True)
    else:
        m.load_state_dict(weights,strict=True)
    target=root(spec['panel'])
    roster_rows=read(spec['requests'])
    model=m.eval().base
    if spec['entropy']:
        from train63 import prepare,selected_rows,data
        validation=data()[1][:24]
        x,y,p,s=prepare(selected_rows(validation,'A0'),'cuda')
        with torch.inference_mode():
            logits=model(x,prop=p,sym=s)[0].float()
        f=target/f'diagnostic_logits/{arm}.pt'
        f.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(logits=logits[y.ne(-100)].cpu(),labels=y[y.ne(-100)].cpu()),f)
    t0=time.monotonic()
    for decoder in spec['decoders']:
        folder=target/f'generation/{arm}/{decoder}'
        folder.mkdir(parents=True,exist_ok=False)
        for block,b in enumerate(range(0,len(roster_rows),GEN_BATCH)):
            check_budget()
            rows,times=decode_block(model,roster_rows[b:b+GEN_BATCH],arm,decoder,digest,block,spec['entropy'])
            write(folder/f'block_{block:03d}.json',dict(records=rows,timing=times))
    write(target/f'generation_{arm}.json',dict(key=key,wall_s=time.monotonic()-t0,spec=spec,sha=digest))
    print(key,round(time.monotonic()-t0,3),flush=True)


if __name__=='__main__':
    import sys
    job(sys.argv[1])
