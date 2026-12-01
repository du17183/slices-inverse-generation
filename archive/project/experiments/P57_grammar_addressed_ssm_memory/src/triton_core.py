"""Fused CUDA scan for the exact P56 diagonal SSM on NVIDIA H20."""
import torch
import triton
import triton.language as tl


@triton.jit
def _scan(X, A, DT, B, C, INITIAL, Y, FINAL, T: tl.constexpr, H: tl.constexpr,
          P: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    head_index = tl.program_id(0)
    batch_index = head_index // H
    head = head_index % H
    idx = tl.arange(0, BLOCK)
    state = tl.load(INITIAL + head_index * BLOCK + idx)
    for t in range(T):
        at = (batch_index * T + t) * H + head
        x = tl.load(X + at * P + idx // N).to(tl.float32)
        b = tl.load(B + at * N + idx % N).to(tl.float32)
        c = tl.load(C + at * N + idx % N).to(tl.float32)
        dt = tl.load(DT + at)
        alpha = tl.exp(tl.load(A + at))
        state = alpha * state + (dt * x) * b
        y = tl.sum((state * c).reshape((P, N)), axis=1)
        tl.store(Y + at * P + tl.arange(0, P), y)
    tl.store(FINAL + head_index * BLOCK + idx, state)


def scan(x, loga, dt, b, c, state):
    batch, steps, heads, head_dim = x.shape
    state_dim = b.shape[-1]
    if head_dim != 32 or state_dim != 16:
        raise ValueError("The P56 production kernel has head_dim=32, state_dim=16")
    y = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    final = torch.empty_like(state)
    _scan[(batch * heads,)](x.contiguous(), loga.contiguous(), dt.contiguous(), b.contiguous(),
                           c.contiguous(), state.contiguous(), y, final, steps, heads, head_dim,
                           state_dim, head_dim * state_dim, enable_fp_fusion=False)
    return y, final
