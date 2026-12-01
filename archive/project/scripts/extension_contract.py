"""Type-only extension seams. The frozen baseline imports none of these interfaces."""
from typing import Protocol

from torch import Tensor


class ConditionEncoder(Protocol):
    def __call__(self, values: Tensor, present: Tensor) -> Tensor:
        """Return condition tokens using only supplied properties and their missingness."""


class ConditionCrossAttention(Protocol):
    def __call__(self, prefix_hidden: Tensor, conditions: Tensor, valid: Tensor) -> Tensor:
        """Return context with static conditions as keys and values."""


class DynamicGatedFusion(Protocol):
    def __call__(self, prefix_hidden: Tensor, conditional_context: Tensor) -> Tensor:
        """Return a residual update computed from the available prefix information."""


class GraphStructureEncoder(Protocol):
    def __call__(self, prefix_tokens: Tensor, valid: Tensor) -> Tensor:
        """Emit per-position features from the graph completed by each position."""


class GraphAttentionBias(Protocol):
    def __call__(self, prefix_graph: Tensor, causal: Tensor) -> Tensor:
        """Return a bias only on allowed causal attention pairs."""


class MatterGPTBaseline(Protocol):
    def __call__(self, x: Tensor, targets: Tensor | None = None,
                 prop: Tensor | None = None, sym: Tensor | None = None) -> tuple:
        """Keep the native v4 sequence model's public call shape."""


class CSGTransformer(MatterGPTBaseline, Protocol):
    """Candidate implementation must preserve the model's public call shape."""
