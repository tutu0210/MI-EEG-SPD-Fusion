"""Tensor-CSPNet adaptation for 3-second 8-30 Hz EEG.

Geometric layers are from the bundled official implementation.
"""
import torch
from torch import nn
from tensor_spd.modules import BiMap, ReEig, LogEig, BatchNormSPD
from tensor_spd import geoopt


class TensorCSPNet(nn.Module):
    def __init__(self, channels, samples, classes, bands=6, windows=3):
        super().__init__()
        hidden = 30
        self.spatial = nn.Sequential(
            BiMap(bands * windows, channels, hidden),
            ReEig(),
            BiMap(bands * windows, hidden, channels),
            BatchNormSPD(momentum=0.1, n=channels),
            ReEig(),
        )
        # Attach the Stiefel manifold explicitly so RiemannianAdam updates
        # both BiMap weights on their manifold.
        for layer in self.spatial:
            if isinstance(layer, BiMap):
                layer._W = geoopt.ManifoldParameter(
                    layer._W.detach(), manifold=geoopt.CanonicalStiefel()
                )
        self.log = LogEig()
        self.temporal = nn.Conv2d(
            1, 48, (windows, bands * channels * channels),
            stride=(1, channels * channels),
        )
        self.classifier = nn.Linear(48, classes)
        self.double()

    def forward(self, x):
        batch, windows, bands, channels, _ = x.shape
        x = x.reshape(batch, windows * bands, channels, channels)
        x = self.log(self.spatial(x))
        x = x.reshape(batch, 1, windows, bands * channels * channels)
        return self.classifier(self.temporal(x).flatten(1))
