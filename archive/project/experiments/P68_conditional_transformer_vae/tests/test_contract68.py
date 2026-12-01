import unittest
import torch
from p68 import P66, read, sha
from latent68 import LatentModel, kl_gaussian, seq_nll
from model27 import read_weight
from train62 import prepare, selected_rows
from kv import KVDecoder

class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=read('manifests/input_lock.json')
        torch.manual_seed(cls.cfg['cpu_seed'])
        cls.m=LatentModel(mean=cls.cfg['mean'],sd=cls.cfg['sd']).eval()
        cls.m.base.load_state_dict(read_weight(cls.cfg['init']),strict=True)
        cls.m.encoder_tokens.load_state_dict(cls.m.base.tok_emb.state_dict())
        cls.batch=prepare(selected_rows(read(P66/'serialization/val_views.json')[:2],'A0')[::2],'cpu')
    def test_kl(self):
        q,ql,p,pl=(torch.randn(7,32) for _ in range(4))
        a,b=(torch.distributions.Normal(x,(v*.5).exp()) for x,v in [(q,ql),(p,pl)])
        torch.testing.assert_close(kl_gaussian(q,ql,p,pl),torch.distributions.kl_divergence(a,b))
    def test_ancestral_causality_and_injection(self):
        x,y,p,s=self.batch
        with torch.inference_mode():
            m=self.m
            z=m.prior(p,s)[0]
            base=m.decode(x,p,s)
            self.assertTrue(torch.equal(base,m.decode(x,p,s,torch.zeros_like(z))))
            self.assertGreater((m.decode(x,p,s,z)-m.decode(x,p,s,z+1)).abs().max().item(),0)
            x2=x.clone()
            x2[:,12:]=0
            t=m.decode(x,p,s,z)[:,:12]
            torch.testing.assert_close(t,m.decode(x2,p,s,z)[:,:12],rtol=1e-5,atol=8e-5)
            k=KVDecoder(m.base)
            with m.bind(z):
                g=torch.cat([k(x[:,:j+1],p,s)[0] for j in range(12)],1)
            torch.testing.assert_close(t,g,rtol=1e-5,atol=8e-5)
            self.assertEqual(len(m.base.prop_nn._forward_hooks),0)
    def test_padding(self):
        x,y,p,s=self.batch
        zz=torch.cat((y,torch.full((len(y),8),-100)),1)
        with torch.inference_mode():
            torch.testing.assert_close(self.m.posterior(y,p,s)[0],self.m.posterior(zz,p,s)[0],
                                       atol=2e-5,rtol=1e-5)
            r=self.m.decode(x,p,s,self.m.prior(p,s)[0])
            ell=seq_nll(r,y)
            self.assertTrue(torch.isfinite(ell).all())
    def test_prior_has_no_tokens_and_reparameterization_has_gradient(self):
        x,y,p,s=self.batch
        q,ql=self.m.posterior(y,p,s)
        pm,pl=self.m.prior(p,s)
        self.assertGreater(self.m.encoder_positions.numel(),0)
        latent=q+(.5*ql).exp()*.1
        val=seq_nll(self.m.decode(x,p,s,latent),y).mean()+kl_gaussian(q,ql,pm,pl).sum(-1).mean()
        grads=torch.autograd.grad(val,(self.m.q_mean.weight,self.m.p_mean.weight,
                                       self.m.proj.weight,self.m.encoder_tokens.weight))
        self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grads))
    def test_inputs(self):
        for f,v in self.cfg['source'].items(): self.assertEqual(sha(f),v)
        self.assertEqual(self.cfg['expected_structures'],64000)
        self.assertEqual(self.cfg['expected_tokens'],9281592)

if __name__=='__main__': unittest.main(verbosity=2)
