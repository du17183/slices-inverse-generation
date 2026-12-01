import unittest

import numpy as np
import torch
from torch import nn

from objectives48 import combine, schedule_weights


class ProjectionTests(unittest.TestCase):
    def check_vector(self,left,right,expected):
        combined,_=combine((torch.tensor(left,dtype=torch.float32),),
                           (torch.tensor(right,dtype=torch.float32),),"GP")
        torch.testing.assert_close(combined[0],torch.tensor(expected,dtype=torch.float32))

    def test_same_direction(self):
        self.check_vector([1,0],[2,0],[1.5,0])

    def test_orthogonal(self):
        self.check_vector([1,0],[0,7],[.5,3.5])

    def test_antiparallel(self):
        self.check_vector([1,0],[-2,0],[.5,0])

    def test_zero_task(self):
        self.check_vector([0,0],[2,1],[1,.5])

    def test_post_projection_and_norm_control(self):
        first=(torch.tensor([2.,3.,-1.]),)
        second=(torch.tensor([-4.,-2.,1.]),)
        p,_=combine(first,second,"GP")
        m,_=combine(first,second,"Norm")
        projected=2*p[0]-first[0]
        matched=2*m[0]-first[0]
        self.assertGreaterEqual(float(projected@first[0]),-2e-6)
        torch.testing.assert_close(projected.norm(),matched.norm())

    def test_exclusive_parameters(self):
        m,a=torch.tensor([1.]),torch.tensor([2.])
        result,_=combine((m,m,None,None),(-a,None,a,None),"GP",.5)
        torch.testing.assert_close(result[0],.5*m)
        torch.testing.assert_close(result[1],.5*m)
        torch.testing.assert_close(result[2],.25*a)
        self.assertIsNone(result[3])

    def test_disabled_combination_and_accumulation(self):
        param=nn.Parameter(torch.tensor([.25,1.]))
        losses=[([sum(param.square())],[sum((param-1).square())]),([sum((param+2).square())],[sum(-param)])]
        main=sum(k[0][0] for k in losses)/2
        aux=sum(k[1][0] for k in losses)/2
        expected,=torch.autograd.grad(.5*(main+.75*aux),param,retain_graph=True)
        da=torch.autograd.grad(main,param,retain_graph=True)
        db=torch.autograd.grad(aux,param)
        out,_=combine(da,db,"standard",.75)
        torch.testing.assert_close(out[0],expected,atol=1e-7,rtol=1e-6)

    def test_bfloat16_fp32_clip_and_adam_state(self):
        layer=nn.Linear(4,2)
        x=torch.linspace(-1,1,8).reshape(2,4)
        opt=torch.optim.AdamW(layer.parameters(),lr=1e-3)
        params=tuple(layer.parameters())
        for i in range(1,3):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu",dtype=torch.bfloat16):
                pred=layer(x).float()
                main,aux=pred.square().mean(),(pred-1).square().mean()
            g1=torch.autograd.grad(main,params,retain_graph=True)
            g2=torch.autograd.grad(aux,params)
            combined,info=combine(g1,g2,"GP")
            self.assertEqual(info.dtype,torch.float32)
            for p,g in zip(params,combined,strict=True):
                self.assertEqual(g.dtype,torch.float32)
                p.grad=g
            torch.nn.utils.clip_grad_norm_(params,.1,error_if_nonfinite=True)
            opt.step()
            self.assertTrue(all(opt.state[p]["step"].item()==i for p in params))

    def test_weighted_schedule(self):
        exposures=np.array([30,100,80,120,40,42])
        direct,reverse,_=schedule_weights(exposures)
        np.testing.assert_array_equal(direct[[0,-1]],[1.,0.])
        np.testing.assert_array_equal(reverse[[0,-1]],[0.,1.])
        self.assertAlmostEqual(np.average(direct,weights=exposures),.5,places=12)
        self.assertAlmostEqual(np.average(reverse,weights=exposures),.5,places=12)


if __name__=="__main__":
    unittest.main(verbosity=2)
