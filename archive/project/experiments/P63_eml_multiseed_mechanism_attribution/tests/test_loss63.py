import torch
from loss62 import batch_objective
from loss63 import objective


def test_p62_path_bitwise():
    x=torch.tensor([[103.,412.],[5.,7.],[3.,3.]],requires_grad=True)
    ln=torch.tensor([[23,23],[5,5],[3,3]])
    a=objective(x,ln,'A5')
    b=batch_objective(x,ln,torch.ones(3,dtype=torch.bool),1.)
    assert a.equal(b)
    assert torch.autograd.grad(a,x,retain_graph=True)[0].equal(torch.autograd.grad(b,x)[0])


def test_hard_gradient_tie():
    ell=torch.tensor([[3.,2.],[20.,20.],[2.,4.]],requires_grad=True)
    ln=torch.tensor([[5,5],[8,8],[7,7]])
    h=objective(ell,ln,'A3')
    grad=torch.autograd.grad(h,ell)[0]
    assert torch.equal(grad,torch.tensor([[0.,.05],[.05,0.],[.05,0.]]))
    f=objective(ell,ln,'A4',torch.tensor([0,1,0]))
    assert torch.equal(torch.autograd.grad(f,ell)[0],torch.tensor([[.05,0.],[0.,.05],[.05,0.]]))


def test_padding_and_complete_sum():
    from loss62 import complete
    logits=torch.randn(2,3,5,requires_grad=True)
    y=torch.tensor([[4,3,-100],[1,3,-100]])
    e,t=complete(logits,y)
    assert t[:,2].eq(0).all() and t[:,1].gt(0).all()
    a=objective(e.reshape(1,2),torch.tensor([[2,2]]),'A2')
    b=torch.nn.functional.cross_entropy(logits.transpose(1,2),y,ignore_index=-100)
    torch.testing.assert_close(a,b)
