"""Execute frozen GenMol/MoCo functions on symbolic token fixtures."""
import ast
import math
import random
import unittest
from types import SimpleNamespace

import torch
from torch import Tensor

from common60 import HERE


def extract(path,klass,names):
    tree=ast.parse(path.read_text())
    block=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name==klass)
    funcs=[f for f in block.body if isinstance(f,ast.FunctionDef) and f.name in names]
    assert len(funcs)==len(names)
    ns=dict(torch=torch,Tensor=Tensor,random=random,math=math)
    exec(compile(ast.Module(funcs,type_ignores=[]),str(path),"exec"),ns)
    return ns


class OfficialGenMol(unittest.TestCase):
    def test_fragment_replacement_source(self):
        p=HERE/"official_repositories/genmol/src/genmol/sampler.py"
        fn=extract(p,"Sampler",{"remask"})["remask"]
        test=[0,21,22,9,29,30,9,57,58,59,1]
        seen=[]
        stub=SimpleNamespace(dot_index=9,model=SimpleNamespace(mask_index=70,config=SimpleNamespace(
                            model=SimpleNamespace(max_position_embeddings=120))),
                            generate=lambda x,**kw:seen.append(x[0].tolist()) or ["encoded"])
        random.seed(18)
        self.assertEqual(fn(stub,"mock",input_ids=torch.tensor([test])),"encoded")
        seq=seen[0]
        self.assertEqual(seq.count(9),2)
        self.assertTrue(5<=seq.count(70)<=15)
        old=[part for part in (test[1:3],test[4:6],test[7:-1])]
        new=[seq[1:seq.index(9)],seq[seq.index(9)+1:len(seq)-1-seq[::-1].index(9)],
             seq[len(seq)-seq[::-1].index(9):-1]]
        self.assertEqual(sum(a==b for a,b in zip(old,new)),2)
        self.assertEqual((seq[0],seq[-1]),(test[0],test[-1]))

    def test_moco_reveal_source(self):
        p=HERE/"official_repositories/bionemo-moco-0.0.2.1/mdlm.py"
        ns=extract(p,"MDLM",{"_subs_parameterization","step_confidence","get_num_steps_confidence"})
        stub=SimpleNamespace(mask_index=6,rng_generator=torch.Generator().manual_seed(11))
        stub._subs_parameterization=lambda logits,x:ns["_subs_parameterization"](stub,logits,x)
        x=torch.tensor([[1,6,0,6,2,6,5]])
        self.assertEqual(ns["get_num_steps_confidence"](stub,x),3)
        clean=x.clone()
        torch.manual_seed(12)
        for step in range(3):
            f=torch.randn(*x.shape,7)
            x=ns["step_confidence"](stub,f,x,step,3,randomness=.8)
            self.assertEqual(int((x==6).sum()),2-step)
            self.assertTrue(torch.equal(x[clean!=6],clean[clean!=6]))


if __name__=="__main__":
    unittest.main(verbosity=2)
