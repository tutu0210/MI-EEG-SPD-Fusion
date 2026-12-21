"""Original MIRepNet path + original covariance MLP + pre-spatial RHOP1."""
import torch
from torch import nn
from model.mlm_rhop1 import MIRepNetRHOP1, SingletonSafeBatchNorm1d


class MIRepNetRiemRHOP(MIRepNetRHOP1):
    def __init__(self, emb_size=256, depth=6, n_classes=3, pretrain=None, **rhop_kwargs):
        super().__init__(emb_size=emb_size, depth=depth, n_classes=n_classes,
                         pretrain=pretrain, **rhop_kwargs)
        self.riem_branch = nn.Sequential(
            nn.Linear(210, 256), SingletonSafeBatchNorm1d(256), nn.ELU(),
            nn.Dropout(0.3), nn.Linear(256, emb_size),
            SingletonSafeBatchNorm1d(emb_size), nn.ELU())
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(3 * emb_size), nn.Dropout(0.5),
            nn.Linear(3 * emb_size, n_classes))

    def forward(self, x, riem_feat):
        if riem_feat.ndim != 2 or riem_feat.shape != (x.shape[0], 210):
            raise ValueError("riem_feat must have shape [B,210] and match the EEG batch")
        deep, shared = self.deep_features(x)
        riem = self.riem_branch(riem_feat)
        rhop = self.rhop_projection(self.rhop(shared))
        fused = torch.cat((deep, riem, rhop), dim=1)
        return fused, self.fusion_head(fused)
