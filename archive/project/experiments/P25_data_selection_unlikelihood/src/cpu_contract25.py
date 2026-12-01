"""Compare local formulas to extracted upstream fragments and sampled MatterGPT gradients."""
import ast
import os
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

from common25 import CFG, HERE, write
from core import vocab_for
from constraints import Grammar, State
from less25 import grads, update_direction, features_for, select_eligible_folds
from model24 import data, groups, load_m1
from negative25 import certified, negative_mass, sequence_label
from training_objectives import genuine_targets


def source_method(relative, name):
    path=HERE/relative
    tree=ast.parse(path.read_text())
    node=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name==name)
    scope={"torch":torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),"exec"),scope)
    return scope[name]


def official_contract():
    probe=torch.nn.Linear(7,5)
    x=torch.randn(3,7)
    y=torch.tensor([1,3,5])%5
    g=torch.autograd.grad(F.cross_entropy(probe(x),y),tuple(probe.parameters()))
    vec=torch.cat([r.flatten() for r in g])
    m=torch.randn_like(vec)*.01
    v=torch.rand_like(vec)*.01
    official=source_method("external/LESS/less/data_selection/collect_grad_reps.py","obtain_gradients_with_adam")

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.probe=probe

        def forward(self, features):
            from types import SimpleNamespace
            return SimpleNamespace(loss=F.cross_entropy(self.probe(features),y))

    torch.testing.assert_close(official(Adapter(),{"features":x},m,v),update_direction(vec,m,v),rtol=0,atol=0)
    seq=source_method("external/Unlikelihood/custom/sequence_penalty_loss.py","ngram_repeat_mask")
    test=torch.tensor([[2,4,6,2,4,6,5,5,9]])
    assert torch.equal(seq(test,3),torch.tensor([[0,0,0,1,1,1,0,0,0]]))
    logits=torch.randn(2,4,7,requires_grad=True)
    choices=torch.tensor([[1,3,4,3],[2,1,3,1]])
    keep=torch.tensor([[0,0,1,0],[1,0,1,0]],dtype=torch.bool)
    picked=logits.log_softmax(-1).gather(-1,choices[...,None]).squeeze(-1)
    expected=(-torch.log((1.0-picked.exp()).clamp_min(1e-5))*keep).sum()
    torch.testing.assert_close(expected,negative_mass(logits,choices,keep))
    total,=torch.autograd.grad(negative_mass(logits,choices,keep),logits)
    assert not total[~keep].any()
    assert bool((total[keep].gather(-1,choices[keep][:,None])>0).all())
    # Local sensitivity is deliberately a mathematics check rather than a trained lambda sweep.
    ce=F.cross_entropy(logits.flatten(0,1),torch.zeros(8,dtype=torch.long))
    penalty=negative_mass(logits,choices,keep)
    sensitivity={}
    for weight in (0.0,CFG["ul"]["lambda_ablation"],CFG["ul"]["main_lambda"]):
        for denom in (1,8,int(keep.sum())):
            obj=ce+weight*penalty/denom
            d,=torch.autograd.grad(obj,logits,retain_graph=True)
            sensitivity[f"{weight}:{denom}"]=dict(loss=float(obj.detach()),gradient_norm=float(d.norm()))
    return sensitivity


def lexical_contract(grammar):
    legal="Na Cl 0 1 ooo 0 1 +oo 0 1 o+o 0 1 oo+ <".split()
    state=State(grammar)
    prefix=[]
    for word in legal:
        assert certified(grammar,state,prefix,word) is None
        if word=="1":
            assert certified(grammar,state,prefix,"9")=="endpoint_out_of_range"
        state.append(word)
        prefix.append(word)
    assert sequence_label(grammar,[grammar.stoi[x] for x in legal],3) is None
    bad="Na Cl 0 1 ooo <".split()
    assert sequence_label(grammar,[grammar.stoi[x] for x in bad],3) is None
    bad="Na Cl 0 0 ooo <".split()
    assert sequence_label(grammar,[grammar.stoi[x] for x in bad],3)["reason"]=="premature_eos"
    benign_dup="Na Cl 0 1 ooo 0 1 ooo <".split()
    assert sequence_label(grammar,[grammar.stoi[x] for x in benign_dup],2) is None


def range_diagnostic(net,tensors,seed):
    net.eval().requires_grad_(False)
    start=time.monotonic()
    layers={
        "head":[net.head.weight],
        "last1":list(net.blocks_1[-1].parameters())+list(net.blocks_2[-1].parameters()),
        "last2":list(net.blocks_1[-2].parameters())+list(net.blocks_2[-2].parameters())}
    parameters=[p for group in layers.values() for p in group]
    for p in parameters:
        p.requires_grad_(True)
    real=genuine_targets(tensors[1],vocab_for("joint",seed)["<"])
    f=features_for(net,tuple(t[:4] for t in tensors),real[:4])
    head_g,_=grads(net.head.weight,f,tensors[1][:4],real[:4],real[:4])
    generator=torch.Generator().manual_seed(2711250500)
    r=torch.linalg.qr(torch.randn((net.head.in_features,32),generator=generator)).Q
    table=[]
    for row in np.random.default_rng(2711250600).choice(len(real),24,False):
        n=int(real[row].sum())
        x,y,p,s=(a[row:row+1] for a in tensors)
        a=time.monotonic()
        z=net(x[:,:n],prop=p,sym=s)[0]
        g=torch.autograd.grad(F.cross_entropy(z[0],y[0,:n]),parameters)
        head=g[0]
        n_last1=len(layers["last1"])
        a1=torch.cat([v.flatten() for v in g[1:1+n_last1]])
        a2=torch.cat([v.flatten() for v in g[1+n_last1:]])
        table.append((head.flatten(), a1, a2, (head@r).flatten(), time.monotonic()-a))
    x,y,p,s=(a[:1] for a in tensors)
    n=int(real[0].sum())
    z=net(x[:,:n],prop=p,sym=s)[0]
    exact,=torch.autograd.grad(F.cross_entropy(z[0],y[0,:n]),[net.head.weight])
    torch.testing.assert_close(exact,head_g[0],atol=1e-6,rtol=1e-4)
    f1={}
    for name, cols in (("head",(0,)),("last_one_dual",(1,)),("last_two_dual",(1,2)),("head_rank32",(3,))):
        def flatten(chunk):
            return torch.cat([chunk[a] for a in cols])
        q=F.normalize(torch.stack([flatten(a) for a in table[:6]]),dim=1).mean(0)
        f1[name]=[(F.normalize(flatten(a),dim=0)@q).item() for a in table[6:]]
    timing={}
    y0=table[0]
    for name,params in (
        ("head_only",layers["head"]),
        ("last_one_dual",layers["last1"]),
        ("last_two_dual",layers["last1"]+layers["last2"])):
        for p_ in parameters:
            p_.requires_grad_(False)
        for p_ in params:
            p_.requires_grad_(True)
        wall=time.monotonic()
        for _ in range(4):
            z=net(x[:,:n],prop=p,sym=s)[0]
            _=torch.autograd.grad(F.cross_entropy(z[0],y[0,:n]),params)
        timing[name]={"params":sum(p_.numel() for p_ in params),"real_row_tokens":n,"seconds_per_row":(time.monotonic()-wall)/4}
    return dict(rows=24,candidate_rows=18,query_rows=6,head_exact_gradient=True,
        scores=f1,spearman={k:float(spearmanr(f1["head"],v).statistic) for k,v in f1.items()},
        elapsed_s=time.monotonic()-start,combined_s_per_row=float(np.mean([a[-1] for a in table])),
        optimizer_fp32_moment_bytes_full=2*4*sum(p_.numel() for p_ in net.parameters()),parameter_timing=timing)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(4)
    torch.manual_seed(2711250601)
    local=official_contract()
    grammar=Grammar(vocab_for("joint",42))
    lexical_contract(grammar)
    identifiers=groups("train")
    fold=select_eligible_folds(identifiers)
    assert len(set().union(*(set(x) for x in fold)))==1903
    assert sum(len(f) for f in fold)==1903
    model,source=load_m1("joint",42)
    receipt=range_diagnostic(model,data("train"),42)
    assert not torch.cuda.is_initialized()
    write(HERE/"data/cpu_contract.json",dict(passed=True,upstream_adam="exact CPU fragment parity",
          upstream_ul="official token penalty and generated ngram mask parity",
          lexical_fixtures="EOS, endpoint, duplicate and verified negatives passed",
          fold_sizes=list(map(len,fold)),model=source,decay_sensitivity=local,**receipt))
    print("P25 mathematical and real checkpoint CPU gates passed",flush=True)


if __name__=="__main__":
    main()
