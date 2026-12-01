"""Pure CPU objective tests; no MatterGPT model is instantiated."""
import torch
from torch.nn import functional as F
from masked_ar_loss import effective_target_mask, masked_ar_loss

ID = 2
y = torch.tensor([[0, 1, ID, ID, ID], [3, 0, 1, 3, 1], [1, ID, ID, ID, ID]])
wanted = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
mask = effective_target_mask(y, ID)
assert torch.equal(mask, wanted)
seed = torch.Generator().manual_seed(974)
scores = torch.randn((3, 5, 4), generator=seed).requires_grad_()
loss, stats = masked_ar_loss(scores, y, ID)
assert torch.allclose(loss, F.cross_entropy(scores[mask], y[mask]))
assert stats["effective_tokens"] == 10 and stats["ignored_padding"] == 5
loss.backward()
assert torch.count_nonzero(scores.grad[~mask]) == 0
assert torch.count_nonzero(scores.grad[:, 1] * wanted[:, 1, None]) > 0
assert torch.count_nonzero(scores.grad[0, 2]) > 0
assert torch.count_nonzero(scores.grad[2, 1]) > 0
assert effective_target_mask(torch.zeros((1, 415), dtype=torch.long), ID).sum() == 415
ending = torch.zeros((1, 415), dtype=torch.long)
ending[:, -1] = ID
assert effective_target_mask(ending, ID).sum() == 415
for bad in (torch.tensor([[ID, ID, ID]]), torch.tensor([[1, ID, 0]])):
    try:
        effective_target_mask(bad, ID)
    except ValueError:
        pass
    else:
        raise AssertionError("malformed target was accepted")
print("PASS: first EOS, excluded padding gradient, reference CE, token counts, horizon, invalid targets; zero model forwards")
