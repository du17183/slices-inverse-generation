import numpy as np
import pytest
import torch

import generate64  # Match the production sampler import order.
from weights64 import merge,validate,norm_alpha
from analyze64 import boot_vectors
from prefix64 import means
from event43 import G


def test_wise_against_author_affine_rule():
    a={'prop_nn.bias':torch.tensor([1.,-3.]),'other':torch.tensor([5.,-3.]),'state':torch.tensor([4])}
    b={'prop_nn.bias':torch.tensor([-1.,3.]),'other':torch.tensor([7.,3.]),'state':torch.tensor([4])}
    for v in (0.,.25,.5,.75,1.):
        c=merge(a,b,dict(property=v,sequence=v))
        for k in a:
            if a[k].is_floating_point():
                torch.testing.assert_close(c[k],(1-v)*a[k]+v*b[k])
            else:
                assert torch.equal(c[k],a[k])
        assert c['other'].untyped_storage().data_ptr()!=a['other'].untyped_storage().data_ptr()


def test_buffer_semantics_and_bad_schema():
    a={'state':torch.tensor([3])}
    with pytest.raises(ValueError,match='Nonfloating'):
        validate(a,{'state':torch.tensor([4])})
    with pytest.raises(ValueError,match='names'):
        validate(a,{'other':torch.tensor([3])})
    with pytest.raises(ValueError,match='coefficients'):
        merge(a,a,dict(property=1.1,sequence=.5))


def test_matching_norm():
    d={'property':{'delta2':.2},'sequence':{'delta2':100.}}
    a,b=.75,.25
    n=norm_alpha(d,a,b)
    assert (100.2*n*n)==pytest.approx(.2*a*a+100*b*b)


def test_joint_requires_a_hit_in_the_sampled_group():
    r=[dict(representative='one',id='one',novel=True,hit=False,reasonable=True),
       dict(representative='one',id='two',novel=True,hit=True,reasonable=True),
       dict(representative=None,id='fail',novel=None,hit=False,reasonable=False)]
    x=boot_vectors(r,np.array([[3,0,0],[0,3,0],[2,1,0],[0,0,3]]),np.array([0,1,2]),3)
    assert x['novel']==pytest.approx([100/3,100/3,100/3,0])
    assert x['joint']==pytest.approx([0,100/3,100/3,0])


def test_masked_kl_uses_common_legal_support():
    n=len(G.stoi)
    a=torch.zeros(2,n);b=a.clone()
    b[:,[2,3]]=13
    mask=torch.zeros(2,n,dtype=torch.bool)
    mask[:,[0,1]]=True
    r=means(a,b,mask,torch.tensor([2,3]))
    assert r['raw']['all']['kl']>0
    assert r['masked']['all']['kl']==0
