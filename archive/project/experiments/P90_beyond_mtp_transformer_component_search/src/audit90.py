"""Strictly load the audited MatterGPT and inspect real CPU activations and gradients."""
from collections import defaultdict
import csv
import inspect
import subprocess
import torch

from common90 import *
from architecture86 import build
from data45 import batch
import core82

def run():
    torch.set_num_threads(3)
    base=build("MLE").base
    cfg=base.config
    assert (cfg.n_layer,cfg.n_head,cfg.n_embd,cfg.block_size,cfg.vocab_size)==(8,8,512,415,183) and not base.uses_flash_attn
    rows=core82.rows(20000)
    counts=defaultdict(int)
    for r in rows:
        for x in r["ids"][1:]:
            counts[x]+=1
    out=[]
    groups=dict(Attention=0,FFN=0,Norm=0,Condition=0,Embedding=0,Fusion=0,Output=0)
    group_for={}
    for name,pa in base.named_parameters():
        if ".attn." in name:
            g="Attention"
        elif ".mlp." in name:
            g="FFN"
        elif ".ln" in name or name.startswith("ln_f."):
            g="Norm"
        elif name.startswith(("prop_nn.","sym_nn.")):
            g="Condition"
        elif "emb" in name:
            g="Embedding"
        elif name.startswith("head."):
            g="Output"
        else:
            g="Fusion"
        groups[g]+=pa.numel()
        group_for[name]=g
    total=sum(groups.values())
    scale={}
    hooks=[]
    for stream,blocks in enumerate((base.blocks_1,base.blocks_2)):
        for i,layer in enumerate(blocks):
            def track(k):
                def obs(_,inputs,output):
                    a=inputs[0]
                    b=output[0]
                    scale[k]=dict(in_rms=float(a.detach().square().mean().sqrt()),out_rms=float(b.detach().square().mean().sqrt()))
                    b.register_hook(lambda g:scale[k].update(grad_rms=float(g.square().mean().sqrt())))
                return obs
            hooks.append(layer.register_forward_hook(track(f"{stream}.{i}")))
    x,y,_,p,s,_=batch(rows[:8])
    base.eval()
    z=base(x,prop=p,sym=s)[0]
    torch.nn.functional.cross_entropy(z.transpose(1,2),y,ignore_index=-100).backward()
    for h in hooks:
        h.remove()
    assert base.head.weight.data_ptr()!=base.tok_emb.weight.data_ptr()
    assert not torch.cuda.is_initialized()
    source=Path(inspect.getsourcefile(type(base)))
    rel=source.relative_to(EXP.parent)
    git=subprocess.run(["git","-C",str(source.parent),"rev-parse","HEAD"],capture_output=True,text=True).stdout.strip() or None
    for key,v in groups.items():
        out.append(dict(module=key,parameters=v,share_pct=100*v/total,
                inference_linear_FLOPs_per_token=2*sum(p.numel() for n,p in base.named_parameters() if group_for[n]==key and p.ndim==2 and "emb" not in n),
                note="Attention adds approximately 4·D·(T+1)/2 per stream block in causal average forward; exclude elementwise ops and FLOPs for loading"))
    with (ROOT/"reports/P90_parameter_and_compute_breakdown.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=tuple(out[0]))
        w.writeheader();w.writerows(out)
    meta=dict(config=vars(cfg),parameters=groups,total=total,model_file=str(source),model_sha256=sha(source),git_commit=git,
              n_probe=8,activation_example=scale,token_count=dict(counts),head_tied=False,layernorm_eps=base.ln_f.eps)
    dump(D/"base_architecture_audit.json",meta)
    (ROOT/"reports/P90_original_mattergpt_architecture_audit.md").write_text(f"""# 冻结 MatterGPT 架构

严格加载 P17 起始权重，共 **{total:,}** 参数。两个独立的八层解码流分别用形成能与七维晶系条件作第一个位置，共享 512 维 token / 绝对位置 / 类型嵌入，最后拼接后做 1024→512 融合、LayerNorm 和 183 类无偏置输出。输出与输入矩阵地址不同，无权重绑定。官方 415 个结构位置加条件共 416 个缓存位置，两个流均执行全深度。源文件 SHA256 `{meta['model_sha256']}`，仓库 HEAD `{git or '未核查'}`。源文件 [MatterGPT]({rel.as_posix()})，前向和 Block 在 158–187、268 行起。若为仓库有工作树补丁，以该文件实际 SHA 为准。

- Attention 为 8 头×64，Q/K/V 与输出各有独立偏置线性投影。当前实际 PyTorch 因果 SDPA、点积分数除 √64、softmax、attention dropout 0.1、输出 dropout 0.1。快速 SDPA 与已有增量缓存为成熟工程路径。没有 Head 混合、QK-Norm、GQA/MQA、RoPE 或相对偏置。
- FFN 是 512→2048→512、GELU、输出 dropout 0.1，4 倍扩张，无 GLU 与专家。每块 FFN 线性代价约 4,194,304 FLOPs/位置，本项参数 **{groups['FFN']:,}**，占 **{100*groups['FFN']/total:.2f}%**。
- Pre-LN、终端 LN，ε={base.ln_f.eps:g}。残差为普通 x+F(x)，无 LayerScale 或动态跳层。原预训练绝对位置表是权重的一部分。更换需明确测初始差异。
- 词表只有 183，分层 softmax 的潜在省量有限。D20000 各 token 频数与八条冻结序列 CPU 激活/梯度 RMS 保存在审计 JSON。训练实际 FLOPs 不从理论代价冒充。

[参数与计算表](P90_parameter_and_compute_breakdown.csv) · [激活、梯度、频数](../manifests/base_architecture_audit.json)。
""")
    print("BASE ARCHITECTURE AUDIT",total,flush=True)

if __name__=="__main__":
    run()
