"""Both candidates have the same H1 deployment and explicit counterfactual controls."""
import numpy as np
import torch


def schedule_weights(counts):
    counts = np.asarray(counts, dtype=np.float64)
    assert counts.ndim == 1 and len(counts) >= 3 and np.all(counts > 0)
    cosine = .5 * (1 + np.cos(np.linspace(0, np.pi, len(counts))))
    basis = 4 * cosine * (1 - cosine)
    correction = (.5 - np.average(cosine, weights=counts)) / np.average(basis, weights=counts)
    assert abs(correction) < .25
    forward = cosine + correction * basis
    reverse = 1 - forward
    assert np.all(np.diff(forward) <= 0) and np.isclose(np.average(forward, weights=counts), .5, atol=1e-12)
    assert np.isclose(np.average(reverse, weights=counts), .5, atol=1e-12)
    return forward, reverse, correction


def shared_grads(first, second):
    shared = [(a.float(), b.float()) for a,b in zip(first,second,strict=True) if a is not None and b is not None]
    if not shared:
        raise ValueError("Empty main/auxiliary parameter intersection")
    n1 = torch.stack([a.square().sum() for a,_ in shared]).sum()
    n2 = torch.stack([b.square().sum() for _,b in shared]).sum()
    dot = torch.stack([(a*b).sum() for a,b in shared]).sum()
    return n1,n2,dot


def combine(first, second, method, coefficient=1.):
    n1,n2,dot = shared_grads(first,second)
    zero = torch.zeros_like(dot)
    projection = torch.minimum(dot,zero) / n1.clamp_min(1e-30)
    cosine = dot / (n1.sqrt()*n2.sqrt()).clamp_min(1e-30)
    scale = torch.ones_like(dot)
    subtract = zero
    if method == "GP":
        subtract = projection
    elif method == "Gate":
        scale = cosine.clamp(0.,1.)
    elif method == "Norm":
        scale = (1 - (dot*projection) / n2.clamp_min(1e-30)).clamp(0.,1.).sqrt()
    elif method != "standard":
        raise ValueError(method)
    output = []
    for a,b in zip(first,second,strict=True):
        if a is None:
            output.append(None if b is None else (coefficient * .5) * b)
        elif b is None:
            output.append(.5 * a)
        else:
            output.append(.5 * (a + coefficient * (scale*b - subtract*a)))
    return output, torch.stack((n1, n2, dot, cosine, scale, subtract))
