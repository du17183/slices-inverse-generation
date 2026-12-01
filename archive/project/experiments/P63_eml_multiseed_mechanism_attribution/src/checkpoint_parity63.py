"""Compare weights shared by hard, soft and fixed objectives without inference."""
import os
from pathlib import Path

import torch

from p63 import TRAIN_SEEDS, ckpt, read, sha, write
from model27 import read_weight


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    result={}
    for s in TRAIN_SEEDS:
        for a,b in (('A5','A3'),('A5','A4'),('A4','A1')):
            da,db=(read(ckpt(s,z,2000)/'state.json') for z in (a,b))
            assert sha(da['path'])==da['sha'] and sha(db['path'])==db['sha']
            left=read_weight(da['path'])
            right=read_weight(db['path'])
            assert left.keys()==right.keys()
            k=0
            total=0
            maximum=0.
            summed=norm=0.
            for name,v in left.items():
                x=right[name]
                assert v.dtype==x.dtype and v.shape==x.shape
                total+=v.numel()
                delta=v.float()-x.float()
                k+=torch.count_nonzero(delta).item()
                maximum=max(maximum,delta.abs().max().item())
                summed+=torch.sum(delta.square(),dtype=torch.float64).item()
                norm+=torch.sum(v.float().square(),dtype=torch.float64).item()
            result[f'{s}:{a}:{b}']=dict(equal_bytes=da['sha']==db['sha'],equal_tensors=k==0,changed_values=k,
                parameters=total,max_abs=maximum,relative_l2=(summed/norm)**.5)
    write('metrics/checkpoint_parity.json', result)
    rows=['| Seed/比较 | 原始容器SHA相同 | 张量相同 | 不同元素 | 最大绝对差 | 相对 L2 |','|---|---|---|---:|---:|---:|']
    for name,a in result.items():
        rows.append(f"| {name} | {a['equal_bytes']} | {a['equal_tensors']} | {a['changed_values']} | {a['max_abs']:.8g} | {a['relative_l2']:.8g} |")
    from p63 import H
    (H/'reports/P63_checkpoint_parity.md').write_text('# 末步权重数值诊断\n\n'+'\n'.join(rows)+'\n\n比较 CPU 装载的末步张量。权重近似程度提供工程机制证据，生成任务继续独立跑。\n')


if __name__=='__main__':
    run()
