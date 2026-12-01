"""Compare the implemented graph and indexing with the exact author preprocessing."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from data45 import batch, get, VOCAB
from model27 import read_weight
from mutor50 import MuToR, register_mask, supervision, validate
from study50 import HERE, START


class AuthorContract(unittest.TestCase):
    def test_official_matrix_positions_targets(self):
        path=HERE/"MuToR/source/MuToR/language_modeling/src/finetune.py"
        tree=ast.parse(path.read_text())
        body=next(f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=="process_input_and_labels_mutor")
        env=dict(np=np,torch=torch)
        exec(compile(ast.Module(body=[body],type_ignores=[]),str(path),"exec"),env)
        method=env[body.name]
        seq=torch.tensor([[91,5,4,3,2,1]])
        labels=seq[:,2:]
        width=labels.shape[1]
        for d in (1,2,3,4):
            _,ref,mask,regs,real,pos,k,_=method(
                {"input_ids":seq.clone(),"question_sizes":torch.tensor([1])},
                SimpleNamespace(min_offset=d-1,max_offset=d-1),92,99)
            perm=torch.cat((real[0][:-1],regs[0][1:]))
            expected=mask[0,0][perm][:,perm].eq(0)
            torch.testing.assert_close(expected,register_mask(width,torch.device("cpu")))
            tar,at=supervision(labels,d)
            keep=tar[0].ne(-100)
            torch.testing.assert_close(tar[0],ref[0,regs[0][1:]])
            torch.testing.assert_close(at[0,keep],pos[0][1:][keep]-1)
            self.assertEqual(k,d-1)

    def test_padding_with_no_cross_sample_bleed(self):
        y=torch.tensor([[2,5,3,-100,-100],[8,6,2,4,7]])
        expected=torch.tensor([[3,-100,-100,-100,-100],[2,4,7,-100,-100]])
        q,p=supervision(y,3)
        torch.testing.assert_close(q,expected)
        torch.testing.assert_close(p[0],torch.full((5,),2))
        torch.testing.assert_close(supervision(y,1)[0],y)

    def test_reproducible_training_offset(self):
        a,b=MuToR("R5"),MuToR("R5")
        one=[a.draw() for _ in range(256)]
        self.assertEqual(one,[b.draw() for _ in one])
        self.assertEqual(set(one),{1,2,3,4})
        c=MuToR("R4")
        self.assertEqual({c.draw() for _ in range(16)},{2})


class MatterGPTContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=MuToR("R5").eval()
        x,y,_,p,s,_=batch(get("A_val")[:2])
        cls.pack=x[:,:38],y[:,:38],p,s

    def test_no_inference_state_or_parameters_changed(self):
        m=self.net
        w=read_weight(START)
        with m.deployment() as base:
            self.assertTrue(all(torch.equal(z,w[n]) for n,z in base.state_dict().items()))
        self.assertEqual(sum(p.numel() for n,p in m.named_parameters() if not n.startswith("base.")),512)

    def test_native_logits_match_and_register_isolation(self):
        x,y,p,s=self.pack
        with torch.no_grad(), self.net.deployment() as base:
            original=base(x,prop=p,sym=s)[0]
            normal,aux,_=self.net(*self.pack,2)
            change,alter,_=self.net(*self.pack,2,vector_override=torch.randn_like(self.net.register_vector))
            torch.testing.assert_close(normal,original,atol=2e-5,rtol=1e-5)
            torch.testing.assert_close(normal,change,atol=0.,rtol=0.)
            self.assertFalse(torch.equal(aux,alter))

    def test_prefix_causality_and_no_register_exchange(self):
        x,y,p,s=self.pack
        c=x.clone()
        c[:,18:]=(c[:,18:]+1)%len(VOCAB)
        with torch.no_grad():
            h,r,_=self.net(x,y,p,s,4)
            hh,rr,_=self.net(c,y,p,s,4)
        torch.testing.assert_close(h[:,:18],hh[:,:18],atol=0.,rtol=0.)
        torch.testing.assert_close(r[:,:18],rr[:,:18],atol=0.,rtol=0.)
        mask=register_mask(38,x.device)
        torch.testing.assert_close(mask[39:,39:],torch.eye(38,dtype=torch.bool))
        self.assertFalse(mask[:39,39:].any())

    def test_register_and_shared_lm_gradients(self):
        m=self.net
        m.zero_grad(set_to_none=True)
        x,y,p,s=self.pack
        loss,h1,aux,n,flops=m.objective(x,y,p,s)
        torch.testing.assert_close(loss,.7*h1+.3*aux)
        aux.backward()
        self.assertTrue(m.register_vector.grad.abs().sum()>0)
        self.assertTrue(m.base.head.weight.grad.abs().sum()>0)
        self.assertTrue(m.base.blocks_1[0].attn.key.weight.grad.abs().sum()>0)
        self.assertTrue(m.base.blocks_2[0].attn.key.weight.grad.abs().sum()>0)
        self.assertGreater(n,0)
        self.assertGreater(flops,0)

    def test_real_validation_report(self):
        m=self.net
        report=validate(m,get("A_val")[:3],torch.device("cpu"))
        self.assertTrue(all(np.isfinite(x) for k,x in report.items() if k!="counts"))
        self.assertGreater(report["counts"]["n1"],report["counts"]["n4"])
