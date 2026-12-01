import ast
import unittest
from types import SimpleNamespace

import torch

from common60 import HERE
from data60 import BOS, EOS, G, MASK, PAD, read_events, serialized
from edit60 import BANNED, choose, inspect_edit, replay
from mdlm60 import Denoiser, corrupt, diffusion_loss, inpaint, noise, reverse_prob, subs


def author(lookup):
    root=HERE/"official_repositories/mdlm"
    source=ast.parse((root/"diffusion.py").read_text())
    klass=next(v for v in source.body if isinstance(v,ast.ClassDef) and v.name=="Diffusion")
    selected=[f for f in klass.body if isinstance(f,ast.FunctionDef) and f.name in lookup]
    ns={"torch":torch,"utils":SimpleNamespace(print_nans=lambda *x:None)}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(root/"diffusion.py"),"exec"),ns)
    return ns


def synthetic():
    # Use a real source row for representative header and legal graph.
    import csv
    from data60 import MANIFEST
    with (MANIFEST/"A_train.csv").open() as f:
        row=next(csv.DictReader(f))
    return [BOS,*[G.stoi[w] for w in row["SLICES"].split()],EOS]


class TestP60(unittest.TestCase):
    def test_author_loglinear(self):
        path=HERE/"official_repositories/mdlm/noise_schedule.py"
        module=ast.parse(path.read_text())
        funcs=[f for c in module.body if isinstance(c,ast.ClassDef) and c.name=="LogLinearNoise"
               for f in c.body if isinstance(f,ast.FunctionDef) and f.name in {"total_noise","rate_noise"}]
        ns={"torch":torch}
        exec(compile(ast.Module(funcs,type_ignores=[]),str(path),"exec"),ns)
        t=torch.tensor([.001,.2,.51,.997,1.],dtype=torch.float64)
        sigma,rate,move=noise(t)
        ref=SimpleNamespace(eps=.001)
        torch.testing.assert_close(sigma,ns["total_noise"](ref,t))
        torch.testing.assert_close(rate,ns["rate_noise"](ref,t))
        torch.testing.assert_close(move,-torch.expm1(-sigma))

    def test_author_qxt(self):
        f=author(["q_xt"])["q_xt"]
        x=torch.zeros(3,100,dtype=torch.long)
        t=torch.tensor([.1,.5,.9])
        torch.manual_seed(48)
        expect=f(SimpleNamespace(mask_index=MASK),x,(t*.999)[:,None])
        actual,_=corrupt(x,t,torch.Generator().manual_seed(48))
        self.assertTrue(torch.equal(actual,expect))

    def test_author_subs_and_objective(self):
        fn=author(["_subs_parameterization","_forward_pass_diffusion"])
        torch.manual_seed(51)
        orig=torch.randint(0,PAD,(4,15))
        l=torch.randn(4,15,PAD+1)
        logit=torch.cat([l,torch.zeros(4,15,1)],dim=-1)
        times=torch.tensor([.04,.2,.5,.98])
        r=SimpleNamespace(neg_infinity=-1e6,mask_index=MASK,T=0,change_of_variables=False,
                          importance_sampling=False,parameterization="subs",_sample_t=lambda *x:times,
                          noise=lambda t:noise(t)[:2])
        h=[]
        def forward(xt,sigma):
            h.append(xt)
            return fn["_subs_parameterization"](r,logit.clone(),xt)
        r.forward=forward
        r.q_xt=lambda x,rate:torch.where(torch.rand(x.shape)<rate,MASK,x)
        reference=fn["_forward_pass_diffusion"](r,orig)
        eq=subs(l,h[0])
        torch.testing.assert_close(eq,forward(h[0],None)[...,:-1])
        torch.testing.assert_close(diffusion_loss(l,orig,h[0]==MASK,times),reference.mean())

    def test_reverse_mass(self):
        for t,s in [(1,.99),(.4,.2),(.125,0.)]:
            bt,bs=t*.999,s*.999
            self.assertAlmostEqual(reverse_prob(t,s),1-bs/bt)
        with self.assertRaises(ValueError):
            reverse_prob(.5,.75)

    def test_padding_and_bidirectionality(self):
        torch.manual_seed(55)
        model=Denoiser(32,2,4).eval()
        x=torch.tensor([[BOS,1,MASK,2,EOS]])
        z=model(x)
        torch.testing.assert_close(z,model(torch.cat([x,torch.full((1,5),PAD)],1))[:,:5])
        x[0,3]=3
        self.assertGreater(float((model(x)[0,2]-z[0,2]).abs().max()),1e-4)
        model(x).square().mean().backward()
        self.assertTrue(model.blocks[0].qkv.weight.grad.isfinite().all())

    def test_real_events_and_matched_masks(self):
        ids=synthetic()
        e=replay(ids)
        self.assertEqual(serialized(e),ids)
        a=choose(e,6001)
        self.assertEqual(a,choose(e,6001))
        self.assertTrue({"B3","B4","B5","B6"}<=a.keys())
        self.assertEqual(len({len(b.slots) for b in a.values()}),1)
        for k,v in a.items():
            self.assertNotIn(len(ids)-1,v.slots)
            if k!="B3":
                self.assertTrue(all(all(i in v.slots for i in range(x[2],x[3])) for x in e if x[0] in v.event_ids))

    def test_fixed_token_and_target_independence(self):
        ids=torch.tensor([synthetic()])
        e=read_events(ids[0].tolist())
        choose_mask=choose(e,6001)["B5"]
        pos=torch.zeros_like(ids,dtype=torch.bool)
        pos[:,list(choose_mask.slots)]=True
        m=Denoiser(32,1,4).eval()
        out=inpaint(m,ids,pos,4,torch.Generator().manual_seed(6110),BANNED)
        ids2=ids.clone()
        ids2[pos]=(ids2[pos]+1)%PAD
        out2=inpaint(m,ids2,pos,4,torch.Generator().manual_seed(6110),BANNED)
        self.assertTrue(torch.equal(out,out2))
        self.assertTrue(torch.equal(out[~pos],ids[~pos]))
        self.assertTrue(all(not (out[pos]==i).any() for i in (*BANNED,MASK)))
        inspect_edit(ids[0].tolist(),ids[0].tolist(),choose_mask)

    def test_replay_refuses_holes_and_wrong_eos(self):
        ids=synthetic()
        for v in (PAD,MASK,EOS):
            bad=ids[:]
            bad[len(ids)//2]=v
            with self.assertRaises(ValueError):
                replay(bad)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
