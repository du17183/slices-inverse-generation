"""Same outer weighting for controlled hard and soft EML objectives."""
import torch
from loss62 import batch_objective as p62_eml


def objective(ell,lengths,arm,fixed=None):
    if ell.ndim!=2 or ell.shape[1]!=2 or ell.shape!=lengths.shape:
        raise ValueError('Two same-length finite certified view slots are required')
    if arm=='A5':
        distinct=torch.ones(len(ell),device=ell.device,dtype=torch.bool)
        return p62_eml(ell,lengths,distinct,1.)
    den=lengths.float().mean(1).sum()
    if arm=='A3':
        # torch.min over the indexed dimension sends the gradient to the first tie.
        losses=ell.min(1).values
    elif arm=='A4':
        if fixed is None or fixed.shape!=(len(ell),):
            raise ValueError('Fixed-Best requires one frozen view id per group')
        losses=ell.gather(1,fixed[:,None]).flatten()
    elif arm in ('A1','A2'):
        losses=ell.mean(1)
    else:
        raise ValueError(f'Unknown arm {arm}')
    return losses.sum()/den


def effective_diagnostics(ell):
    gaps=ell[:,1]-ell[:,0]
    return gaps,torch.softmax(-ell.float(),dim=1),ell.argmin(1)
