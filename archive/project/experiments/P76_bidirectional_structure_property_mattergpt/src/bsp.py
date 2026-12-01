"""Shared MatterGPT backbone with a structure-only auxiliary property readout."""
import torch
from torch import nn
from torch.nn import functional as F


class PropertyNormalization(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32).clone()
        scale = torch.as_tensor(scale, dtype=torch.float32).clone()
        if (mean.ndim != 1 or not mean.numel() or scale.shape != mean.shape
                or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()
                or (scale <= 0).any()):
            raise ValueError("Expected finite training-only means and positive scales")
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)

    @classmethod
    def fit(cls, train_labels, present):
        _check_labels(train_labels, present)
        columns = [v[m].float() for v, m in zip(train_labels.T, present.T, strict=True)]
        if any(not column.numel() for column in columns):
            raise ValueError("Cannot fit normalization for an unobserved training property")
        scale = torch.stack([v.std(unbiased=False) for v in columns])
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        return cls(torch.stack([v.mean() for v in columns]), scale)


def _check_labels(labels, present):
    if labels.ndim != 2 or present.shape != labels.shape or present.dtype != torch.bool:
        raise ValueError("Expected [batch, properties] labels and Boolean presence mask")
    if not labels.is_floating_point() or not torch.isfinite(labels[present]).all():
        raise ValueError("Present property values must be finite floats")


class BidirectionalMatterGPT(nn.Module):
    """Property predictions are normalized. The generation entry uses native logits."""

    def __init__(self, backbone, normalization, *, bos, eos, hidden_width=128):
        super().__init__()
        if bos == eos:
            raise ValueError("BOS and EOS must be distinct")
        self.backbone = backbone
        self.normalization = normalization
        self.bos = bos
        self.eos = eos
        self.property_head = nn.Sequential(
            nn.Linear(backbone.config.n_embd, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, normalization.mean.numel()),
        )

    def generate_forward(self, tokens, targets=None, *, prop, sym):
        return self.backbone(tokens, targets=targets, prop=prop, sym=sym)

    def structure_features(self, tokens, lengths):
        """Rows contain BOS, the SLICES, the first EOS, then right padding."""
        if tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ValueError("Expected [batch, length] int64 token IDs")
        batch, width = tokens.shape
        if (not batch or not 3 <= width <= self.backbone.block_size
                or lengths.shape != (batch,) or lengths.dtype != torch.long
                or lengths.device != tokens.device
                or (lengths < 3).any() or (lengths > width).any()):
            raise ValueError("Invalid structure lengths or context window")
        index = torch.arange(batch, device=tokens.device)
        interior = torch.arange(width, device=tokens.device)[None, :] < lengths[:, None] - 1
        if ((tokens[:, 0] != self.bos).any() or (tokens[index, lengths - 1] != self.eos).any()
                or ((tokens == self.eos) & interior).any()
                or ((tokens[:, 1:] == self.bos) & interior[:, 1:]).any()):
            raise ValueError("Expected one initial BOS and first EOS at the declared boundary")
        # Future pad tokens cannot contribute to the selected hidden state.
        model = self.backbone
        types = torch.ones_like(tokens)
        x = model.drop(model.tok_emb(tokens) + model.pos_emb[:, :width, :] + model.type_emb(types))
        x1 = x2 = x
        for layer in model.blocks_1:
            x1, _ = layer(x1)
        for layer in model.blocks_2:
            x2, _ = layer(x2)
        h = model.ln_f(model.linear(torch.cat((x1[index, lengths-1], x2[index, lengths-1]), dim=-1)))
        return h

    def predict(self, tokens, lengths):
        return self.property_head(self.structure_features(tokens, lengths))

    def property_loss(self, prediction, labels, present):
        _check_labels(labels, present)
        if prediction.shape != labels.shape or prediction.size(1) != self.normalization.mean.numel():
            raise ValueError("Prediction shape does not match the property contract")
        if not present.any():
            return prediction.float().sum() * 0
        means = self.normalization.mean.expand_as(labels)
        scales = self.normalization.scale.expand_as(labels)
        normalized = (labels[present].float() - means[present]) / scales[present]
        return F.huber_loss(prediction[present].float(), normalized, delta=1., reduction="mean")

    def training_loss(self, tokens, targets, *, prop, sym, structure, lengths, labels, present, weight):
        generation = self.generate_forward(tokens, targets, prop=prop, sym=sym)[1]
        if weight == 0:
            return generation, generation, None
        if weight < 0:
            raise ValueError("Auxiliary weight must be nonnegative")
        auxiliary = self.property_loss(self.predict(structure, lengths), labels, present)
        return generation + weight * auxiliary, generation, auxiliary
