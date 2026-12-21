"""Independent PyTorch adaptation of Zhao et al. TCANet (2025).

Architecture reference: https://github.com/snailpt/TCANet/blob/main/TCANet.py
DOI: 10.1007/s11571-025-10275-5. See README for protocol adaptations.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class TemporalMeanPool(nn.Module):
    """Nonoverlapping mean, avoiding CUDA average-pooling backward kernels."""
    def __init__(self, width=56):
        super().__init__()
        self.width = width

    def forward(self, x):
        n = x.shape[-1] // self.width
        return x[..., :n*self.width].reshape(*x.shape[:-1], n, self.width).mean(-1)


class CausalConv(nn.Conv1d):
    def forward(self, x):
        return super().forward(F.pad(x, ((self.kernel_size[0]-1)*self.dilation[0], 0)))


class TemporalResidual(nn.Module):
    def __init__(self, incoming, dilation):
        super().__init__()
        self.skip = nn.Identity() if incoming == 16 else nn.Conv1d(incoming, 16, 1, bias=False)
        self.layers = nn.Sequential(
            CausalConv(incoming, 16, 4, dilation=dilation, bias=False),
            nn.BatchNorm1d(16), nn.ELU(), nn.Dropout(0.25),
            CausalConv(16, 16, 4, dilation=dilation, bias=False),
            nn.BatchNorm1d(16), nn.ELU(), nn.Dropout(0.25))

    def forward(self, x):
        return F.elu(self.layers(x) + self.skip(x))


class AttentionResidual(nn.Module):
    """Author implementation uses post-LN attention, without an active FFN."""
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(16, 16)
        self.k = nn.Linear(16, 16)
        self.v = nn.Linear(16, 16)
        self.projection = nn.Linear(16, 16)
        self.attention_dropout = nn.Dropout(0.5)
        self.residual_dropout = nn.Dropout(0.5)
        self.norm = nn.LayerNorm(16)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = [layer(x).reshape(b, t, 2, 8).transpose(1, 2)
                   for layer in (self.q, self.k, self.v)]
        # Preserve author's sqrt(embedding), rather than sqrt(head dimension).
        attention = self.attention_dropout((q @ k.transpose(-1, -2) / math.sqrt(16)).softmax(-1))
        features = (attention @ v).transpose(1, 2).reshape(b, t, 16)
        return self.norm(x + self.residual_dropout(self.projection(features)))


class TCANet(nn.Module):
    def __init__(self, channels, samples, classes):
        super().__init__()
        if samples < 56:
            raise ValueError('TCANet requires at least 56 time samples')
        self.channels, self.samples = channels, samples
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 16, (1, width), padding='same'),
                nn.Conv2d(16, 16, (channels, 1), groups=16),
                nn.BatchNorm2d(16), nn.ELU(), TemporalMeanPool(56), nn.Dropout(0.5))
            for width in (125, 62, 31)])
        self.temporal = nn.Sequential(TemporalResidual(48, 1), TemporalResidual(16, 2))
        self.attention = nn.Sequential(*[AttentionResidual() for _ in range(6)])
        self.dropout = nn.Dropout(0.25)
        self.classifier = nn.Linear(16*(samples//56), classes)
        self.classifier.register_forward_pre_hook(self._max_norm)

    @staticmethod
    def _max_norm(module, inputs):
        # Preserve author's column-wise classifier max-norm of 0.25.
        with torch.no_grad():
            norms = module.weight.norm(dim=0, keepdim=True)
            module.weight.mul_(norms.clamp(max=0.25)/(norms+1e-8))

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.channels, self.samples):
            raise ValueError('Expected N,C,T matching model channels/samples')
        features = torch.cat([branch(x.unsqueeze(1)) for branch in self.branches], 1).squeeze(2)
        features = self.temporal(features).transpose(1, 2)
        features = self.dropout(features + self.attention(features)).flatten(1)
        return self.classifier(features)


def build_model(method, channels, samples, classes):
    if method != 'tcanet':
        raise ValueError(method)
    return TCANet(channels, samples, classes)
