"""P56's recurrence, with a fused Triton path and separately computed SSD oracle."""
import ast
from pathlib import Path

import torch
from torch.nn import functional as F

from hybrid import ReferenceMixer


def reference(x, loga, dt, b, c, state):
    outputs = []
    for t in range(x.shape[1]):
        a = loga[:, t].exp()
        state = a[..., None, None] * state + (dt[:, t, :, None, None] * x[:, t, :, :, None]) * b[:, t, :, None, :]
        outputs.append((state * c[:, t, :, None, :]).sum(-1))
    return torch.stack(outputs, dim=1), state


def load_ssd_oracle():
    path = Path(__file__).resolve().parents[1] / "vendor/ssd_minimal.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    # The fast import is used only by the upstream demo, never by the paper's oracle.
    allowed = {"segsum", "ssd_minimal_discrete"}
    tree.body = [node for node in tree.body if
                 (isinstance(node, (ast.Import, ast.ImportFrom)) and
                  not getattr(node, "module", "").startswith("mamba_ssm"))
                 or (isinstance(node, ast.FunctionDef) and node.name in allowed)]
    scope = {}
    exec(compile(tree, str(path), "exec"), scope)
    return scope["ssd_minimal_discrete"]


def ssd_oracle(x, loga, dt, b, c, state):
    # Pad with identity dynamics and zero inputs so the final state remains physical.
    pad = (-x.shape[1]) % 16
    z = (x * dt[..., None], loga, b, c)
    data = [F.pad(v, (0, 0) * (v.ndim - 2) + (0, pad)) if pad else v for v in z]
    y, last = load_ssd_oracle()(*data, block_len=16, initial_states=state[:, None])
    return y[:, :x.shape[1]], last


def make_backend(name):
    if name == "torch":
        return reference
    if name == "ssd":
        return ssd_oracle
    if name == "cuda":
        from triton_core import scan
        return scan
    raise ValueError(name)


def projection(core: ReferenceMixer, hidden, quantize):
    shape = (*hidden.shape[:2], core.h)
    values = [core.x(hidden).reshape(*shape, core.p), core.b(hidden).reshape(*shape, core.n),
              core.c(hidden).reshape(*shape, core.n), core.dt(hidden)]
    if quantize:
        values = [v.to(torch.bfloat16) for v in values]
    x, b, c, dt = values
    dt = F.softplus(dt.float())
    loga = -dt * core.log_decay.exp()
    return x, loga, dt, b, c
