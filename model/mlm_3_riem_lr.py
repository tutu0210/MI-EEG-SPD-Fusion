"""Original two-branch architecture with strict checkpoint loading."""
from torch import nn
from model.mlm_riem import MIRepNetRiemannianConcat
from model.mlm_rhop1 import MIRepNetRHOP1, SingletonSafeBatchNorm1d


class MIRepNetRiemLR(MIRepNetRiemannianConcat):
    def __init__(self, emb_size=256, depth=6, n_classes=3, pretrain=None):
        super().__init__(emb_size=emb_size, depth=depth, n_classes=n_classes,
                         riem_dim=210, pretrain=None, freeze_backbone=False)
        self.pretrain_report = {"path": None, "loaded_tensors": 0}
        if pretrain is not None:
            MIRepNetRHOP1.load_backbone(self, pretrain)
        self.backbone.clshead = nn.Identity()
        self.backbone.embedding.chan_embed.requires_grad_(False)
        for i, layer in enumerate(self.riem_branch):
            if isinstance(layer, nn.BatchNorm1d):
                self.riem_branch[i] = SingletonSafeBatchNorm1d(layer.num_features)

    def forward(self, x, riem_feat):
        if riem_feat.ndim != 2 or riem_feat.shape != (x.shape[0], 210):
            raise ValueError("Expected riem_feat [B,210] paired with EEG")
        return super().forward(x, riem_feat)
