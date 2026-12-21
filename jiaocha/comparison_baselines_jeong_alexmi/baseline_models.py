"""Explicit baseline definitions for N,C,T EEG. See README for provenance."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class CNN2D(nn.Module):
    """Generic convolution over the channel-by-time matrix."""
    def __init__(self, channels, classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, (3, 25), padding=(1, 12)),
            nn.BatchNorm2d(16), nn.ELU(), nn.AvgPool2d((1, 4)),
            nn.Conv2d(16, 32, (3, 15), padding=(1, 7)),
            nn.BatchNorm2d(32), nn.ELU(), nn.AvgPool2d((1, 4)),
            nn.Conv2d(32, 64, (channels, 1)),
            nn.ELU(), nn.AdaptiveAvgPool2d((1, 8)),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(512, classes))

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


class CNN3D(nn.Module):
    """Generic Conv3d over channel x STFT frequency x STFT time, no scalp grid."""
    def __init__(self, channels, classes):
        super().__init__()
        self.register_buffer("window", torch.hann_window(128))
        self.features = nn.Sequential(
            nn.Conv3d(1, 8, (3, 3, 5), padding=(1, 1, 2)),
            nn.BatchNorm3d(8), nn.ELU(), nn.AvgPool3d((1, 2, 2)),
            nn.Conv3d(8, 16, (3, 3, 3), padding=1),
            nn.BatchNorm3d(16), nn.ELU(), nn.AdaptiveAvgPool3d((2, 2, 4)),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(256, classes))

    def forward(self, x):
        batch, channels, samples = x.shape
        spectrum = torch.stft(x.reshape(-1, samples), n_fft=128, hop_length=32,
                              window=self.window, center=False, return_complex=True)
        # FFT bins 5..15 at 250 Hz correspond to 9.77..29.30 Hz.
        spectrum = torch.log1p(spectrum[:, 5:16].abs().square())
        volume = spectrum.reshape(batch, 1, channels, 11, -1)
        return self.head(self.features(volume))


class LSTMClassifier(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.lstm = nn.LSTM(channels, 64, num_layers=2, dropout=0.5, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(64, classes))

    def forward(self, x):
        sequence, _ = self.lstm(x.transpose(1, 2))
        return self.head(sequence.mean(dim=1))


class TransformerClassifier(nn.Module):
    """Pure Transformer on nonoverlapping 25-sample multichannel patches."""
    def __init__(self, channels, samples, classes):
        super().__init__()
        self.patch = nn.Linear(channels * 25, 64)
        tokens = math.ceil(samples / 25)
        positions = torch.arange(tokens).float().unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, 64, 2).float() * (-math.log(10000) / 64))
        encoding = torch.zeros(tokens, 64)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        encoding[:, 1::2] = torch.cos(positions * frequencies)
        self.register_buffer("positions", encoding.unsqueeze(0))
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.3,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Dropout(0.5), nn.Linear(64, classes))

    def forward(self, x):
        batch, channels, samples = x.shape
        x = F.pad(x, (0, (-samples) % 25))
        x = x.reshape(batch, channels, -1, 25).permute(0, 2, 1, 3).flatten(2)
        x = self.encoder(self.patch(x) + self.positions)
        return self.head(x.mean(dim=1))


class ShallowConvNet(nn.Module):
    """Schirrmeister temporal/spatial convolution, square, mean pool, log."""
    def __init__(self, channels, samples, classes):
        super().__init__()
        self.temporal = nn.Conv2d(1, 40, (1, 25))
        self.spatial = nn.Conv2d(40, 40, (channels, 1), bias=False)
        self.norm = nn.BatchNorm2d(40, eps=1e-5, momentum=0.1)
        self.dropout = nn.Dropout(0.5)
        tokens = (samples - 25 + 1 - 75) // 15 + 1
        self.head = nn.Linear(40 * tokens, classes)

    def forward(self, x):
        x = self.norm(self.spatial(self.temporal(x.unsqueeze(1))))
        x = F.avg_pool2d(x.square(), (1, 75), stride=(1, 15))
        return self.head(self.dropout(x.clamp_min(1e-7).log()).flatten(1))

    @torch.no_grad()
    def constrain(self):
        for weight, limit in [(self.temporal.weight, 2.), (self.spatial.weight, 2.),
                              (self.head.weight, 0.5)]:
            norms = weight.flatten(1).norm(dim=1).clamp_min(1e-12)
            weight.mul_((limit / norms).clamp_max(1).reshape((-1,) + (1,) * (weight.ndim-1)))


class GraphLayer(nn.Module):
    """Author EEG-ARNN aggregation and learnable time weights."""
    def __init__(self, samples):
        super().__init__()
        self.theta = nn.Parameter(torch.randn(samples))
        self.bias = nn.Parameter(torch.zeros(1, 1, 1, samples))

    def forward(self, adjacency, x):
        return torch.einsum("ce,abed->abcd", adjacency, x) * self.theta + self.bias


class EEGARNN(nn.Module):
    """Author's three-GCN network with dimensions adapted to C,T,K."""
    def __init__(self, channels, samples, classes):
        super().__init__()
        # No electrode graph was supplied. Use normalized complete graph.
        self.adjacency = nn.Parameter(torch.ones(channels, channels) / channels)
        self.conv = nn.Conv2d(1, 16, (1, 16))
        self.norm1 = nn.BatchNorm2d(16)
        self.graph1 = GraphLayer(samples)
        self.graphnorm1 = nn.BatchNorm2d(16)
        self.depth1 = nn.Conv2d(16, 16, (1, 8), groups=16)
        self.norm2 = nn.BatchNorm2d(16)
        self.graph2 = GraphLayer(samples // 4)
        self.graphnorm2 = nn.BatchNorm2d(16)
        self.depth2 = nn.Conv2d(16, 16, (1, 8), groups=16)
        self.norm3 = nn.BatchNorm2d(16)
        self.graph3 = GraphLayer(samples // 4 // 2)
        self.graphnorm3 = nn.BatchNorm2d(16)
        self.spatial = nn.Conv2d(16, 16, (channels, 1), groups=16)
        self.pointwise = nn.Conv2d(16, 32, 1)
        self.norm4 = nn.BatchNorm2d(32)
        self.drop = nn.Dropout2d(0.25)
        self.head = nn.Linear(32 * (samples // 4 // 2 // 4), classes)

    def activate(self, x, norm):
        return self.drop(F.elu(norm(x)))

    def forward(self, x):
        x = self.activate(self.conv(F.pad(x.unsqueeze(1), (7, 8, 0, 0))), self.norm1)
        x = self.activate(self.graph1(self.adjacency, x), self.graphnorm1)
        x = F.elu(self.norm2(self.depth1(F.pad(x, (3, 4, 0, 0)))))
        x = self.drop(F.avg_pool2d(x, (1, 4)))
        x = self.activate(self.graph2(self.adjacency, x), self.graphnorm2)
        x = F.elu(self.norm3(self.depth2(F.pad(x, (3, 4, 0, 0)))))
        x = self.drop(F.avg_pool2d(x, (1, 2)))
        x = self.activate(self.graph3(self.adjacency, x), self.graphnorm3)
        x = F.elu(self.norm4(self.pointwise(self.spatial(x))))
        return self.head(self.drop(F.avg_pool2d(x, (1, 4))).flatten(1))


def build_model(method, channels, samples, classes):
    constructors = {
        "cnn2d": lambda: CNN2D(channels, classes),
        "cnn3d": lambda: CNN3D(channels, classes),
        "lstm": lambda: LSTMClassifier(channels, classes),
        "transformer": lambda: TransformerClassifier(channels, samples, classes),
        "shallowconvnet": lambda: ShallowConvNet(channels, samples, classes),
        "eeg_arnn": lambda: EEGARNN(channels, samples, classes),
    }
    return constructors[method]()
